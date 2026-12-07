import os
import uuid
from datetime import datetime, timezone

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.utils import secure_filename

from config import Config
from database import (
    get_analysis,
    get_prediction,
    init_db,
    list_session_analyses,
    save_analysis,
    save_prediction,
)
from models.predict import (
    PredictionInputError,
    load_model_metadata,
    predict_credit_risk,
)
from models.preprocessing import FEATURE_COLUMNS, FEATURE_METADATA
from utils.financial_analyzer import analyze_transactions
from utils.recommendations import generate_financial_recommendations
from utils.report_generator import generate_pdf_report
from utils.transaction_processor import (
    TransactionValidationError,
    allowed_file,
    load_and_validate_transactions,
)


def create_app(test_config: dict | None = None) -> Flask:
    """Application factory for FinCred AI."""
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    Config.ensure_directories()
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["REPORTS_FOLDER"], exist_ok=True)
    init_db(app.config["DATABASE_PATH"])

    @app.before_request
    def ensure_session_token() -> None:
        if "session_token" not in session:
            session["session_token"] = str(uuid.uuid4())

    @app.errorhandler(413)
    def file_too_large(_error):
        flash("Uploaded file exceeds the 10 MB size limit.", "danger")
        return redirect(url_for("index")), 413

    @app.route("/", methods=["GET", "POST"])
    def index():
        token = session["session_token"]
        if request.method == "POST":
            return _handle_file_upload()

        preview = None
        staged = session.get("staged_upload")
        if staged and os.path.exists(staged.get("filepath", "")):
            try:
                parsed = load_and_validate_transactions(staged["filepath"])
                preview = {
                    "filename": staged["original_filename"],
                    "row_count": parsed["row_count"],
                    "has_categories": parsed["has_categories"],
                    "columns_detected": parsed["columns_detected"],
                    "rows": parsed["transactions"][:25],
                    "truncated": parsed["row_count"] > 25,
                }
            except TransactionValidationError:
                session.pop("staged_upload", None)

        recent_analyses = list_session_analyses(app.config["DATABASE_PATH"], token, limit=5)
        current_analysis = None
        if session.get("current_analysis_id"):
            current_analysis = get_analysis(
                app.config["DATABASE_PATH"], session["current_analysis_id"], token
            )
        current_prediction = None
        if session.get("current_prediction_id"):
            current_prediction = get_prediction(
                app.config["DATABASE_PATH"], session["current_prediction_id"], token
            )

        return render_template(
            "index.html",
            preview=preview,
            recent_analyses=recent_analyses,
            current_analysis=current_analysis,
            current_prediction=current_prediction,
        )

    @app.route("/upload", methods=["POST"])
    def upload():
        return _handle_file_upload()

    def _handle_file_upload():
        if "file" not in request.files:
            flash("No file part found in the upload request.", "danger")
            return redirect(url_for("index"))

        file = request.files["file"]
        if not file or not file.filename or file.filename.strip() == "":
            flash("Please choose a CSV or Excel (.xlsx) file before uploading.", "warning")
            return redirect(url_for("index"))

        original_name = secure_filename(file.filename)
        if not allowed_file(original_name, app.config["ALLOWED_EXTENSIONS"]):
            flash(
                "Unsupported file type. Only .csv and .xlsx transaction files are accepted.",
                "danger",
            )
            return redirect(url_for("index"))

        staged_name = f"{uuid.uuid4().hex}_{original_name}"
        staged_path = os.path.join(app.config["UPLOAD_FOLDER"], staged_name)
        file.save(staged_path)

        try:
            parsed = load_and_validate_transactions(staged_path)
        except TransactionValidationError as exc:
            if os.path.exists(staged_path):
                os.remove(staged_path)
            for err in exc.errors:
                flash(err, "danger")
            return redirect(url_for("index"))

        old_staged = session.get("staged_upload")
        if old_staged and os.path.exists(old_staged.get("filepath", "")):
            if old_staged["filepath"] != staged_path:
                try:
                    os.remove(old_staged["filepath"])
                except OSError:
                    pass

        session["staged_upload"] = {
            "filepath": staged_path,
            "original_filename": original_name,
        }
        flash(
            f"Validated {parsed['row_count']} transactions in '{original_name}'. "
            "Review the preview below and click 'Confirm & Analyze'.",
            "success",
        )
        return redirect(url_for("index"))

    @app.route("/load-sample", methods=["POST"])
    def load_sample():
        candidates = [
            os.path.join(app.config["BASE_DIR"], "sample_transactions.csv"),
            os.path.join(app.config["DATASETS_FOLDER"], "sample_transactions.csv"),
            os.path.join(app.config["UPLOAD_FOLDER"], "sample_transactions.csv"),
        ]
        sample_path = next((p for p in candidates if os.path.exists(p)), None)
        if not sample_path:
            flash("Sample transaction file was not found.", "danger")
            return redirect(url_for("index"))

        staged_name = f"{uuid.uuid4().hex}_sample_transactions.csv"
        staged_path = os.path.join(app.config["UPLOAD_FOLDER"], staged_name)
        with open(sample_path, "rb") as src, open(staged_path, "wb") as dst:
            dst.write(src.read())

        session["staged_upload"] = {
            "filepath": staged_path,
            "original_filename": "sample_transactions.csv",
        }
        flash(
            "Loaded sample_transactions.csv for preview. Click 'Confirm & Analyze' to run analysis.",
            "info",
        )
        return redirect(url_for("index"))

    @app.route("/analyze", methods=["POST"])
    def analyze():
        token = session["session_token"]
        staged = session.get("staged_upload")
        if not staged or not os.path.exists(staged.get("filepath", "")):
            flash("No validated upload found to analyze. Please upload a file first.", "warning")
            return redirect(url_for("index"))

        filepath = staged["filepath"]
        filename = staged["original_filename"]

        try:
            parsed = load_and_validate_transactions(filepath)
        except TransactionValidationError as exc:
            for err in exc.errors:
                flash(err, "danger")
            return redirect(url_for("index"))
        finally:
            session.pop("staged_upload", None)
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except OSError:
                    pass

        analysis = analyze_transactions(
            parsed["transactions"], has_categories=parsed["has_categories"]
        )
        analysis["recommendations"] = generate_financial_recommendations(analysis)

        analysis_id = save_analysis(
            db_path=app.config["DATABASE_PATH"],
            session_token=token,
            filename=filename,
            analysis=analysis,
            transactions=parsed["transactions"],
        )
        session["current_analysis_id"] = analysis_id
        flash(f"Financial analysis completed for '{filename}'.", "success")
        return redirect(url_for("dashboard"))

    @app.route("/dashboard")
    def dashboard():
        token = session["session_token"]
        requested_id = request.args.get("analysis_id", type=int)
        analysis_id = requested_id or session.get("current_analysis_id")

        analysis = None
        if analysis_id:
            analysis = get_analysis(app.config["DATABASE_PATH"], analysis_id, token)
            if analysis and requested_id:
                session["current_analysis_id"] = requested_id

        recent_analyses = list_session_analyses(app.config["DATABASE_PATH"], token, limit=8)
        if analysis is None and recent_analyses:
            latest_id = recent_analyses[0]["id"]
            analysis = get_analysis(app.config["DATABASE_PATH"], latest_id, token)
            session["current_analysis_id"] = latest_id

        current_prediction = None
        if session.get("current_prediction_id"):
            current_prediction = get_prediction(
                app.config["DATABASE_PATH"], session["current_prediction_id"], token
            )

        return render_template(
            "dashboard.html",
            analysis=analysis,
            recent_analyses=recent_analyses,
            current_prediction=current_prediction,
        )

    @app.route("/prediction", methods=["GET", "POST"])
    def prediction():
        token = session["session_token"]
        metadata = load_model_metadata()
        form_values = {
            col: FEATURE_METADATA[col]["default"] for col in FEATURE_COLUMNS
        }
        prediction_result = None

        if request.method == "POST":
            raw_inputs = {col: request.form.get(col, "") for col in FEATURE_COLUMNS}
            form_values = raw_inputs
            try:
                prediction_result = predict_credit_risk(raw_inputs)
                pred_id = save_prediction(
                    db_path=app.config["DATABASE_PATH"],
                    session_token=token,
                    model_name=prediction_result["model_name"],
                    inputs=prediction_result["inputs"],
                    predicted_class=prediction_result["predicted_class"],
                    risk_label=prediction_result["risk_category"],
                    probability=prediction_result["default_probability"],
                    explanation=prediction_result["explanation"],
                )
                session["current_prediction_id"] = pred_id
                flash("Credit risk prediction generated using trained ML model.", "success")
            except PredictionInputError as exc:
                for err in exc.errors:
                    flash(err, "danger")
            except FileNotFoundError as exc:
                flash(str(exc), "danger")
        elif session.get("current_prediction_id"):
            saved = get_prediction(
                app.config["DATABASE_PATH"], session["current_prediction_id"], token
            )
            if saved:
                form_values = saved["inputs"]
                prediction_result = {
                    "model_name": saved["model_name"],
                    "inputs": saved["inputs"],
                    "predicted_class": saved["predicted_class"],
                    "predicted_label": (
                        "Elevated Delinquency Risk (Class 1)"
                        if saved["predicted_class"] == 1
                        else "Low Delinquency Risk (Class 0)"
                    ),
                    "risk_category": saved["risk_label"],
                    "risk_color": (
                        "success"
                        if saved["risk_label"] == "Low Risk"
                        else "warning"
                        if saved["risk_label"] == "Moderate Risk"
                        else "danger"
                    ),
                    "default_probability": saved["probability"],
                    "repayment_probability": round(100.0 - saved["probability"], 2),
                    "explanation": saved["explanation"],
                }

        return render_template(
            "prediction.html",
            feature_columns=FEATURE_COLUMNS,
            feature_meta=FEATURE_METADATA,
            form_values=form_values,
            prediction=prediction_result,
            metadata=metadata,
        )

    @app.route("/report")
    def report():
        token = session["session_token"]
        analysis = None
        if session.get("current_analysis_id"):
            analysis = get_analysis(
                app.config["DATABASE_PATH"], session["current_analysis_id"], token
            )

        prediction_data = None
        if session.get("current_prediction_id"):
            saved = get_prediction(
                app.config["DATABASE_PATH"], session["current_prediction_id"], token
            )
            if saved:
                prediction_data = {
                    "model_name": saved["model_name"],
                    "inputs": saved["inputs"],
                    "predicted_class": saved["predicted_class"],
                    "predicted_label": (
                        "Elevated Delinquency Risk (Class 1)"
                        if saved["predicted_class"] == 1
                        else "Low Delinquency Risk (Class 0)"
                    ),
                    "risk_category": saved["risk_label"],
                    "default_probability": saved["probability"],
                    "repayment_probability": round(100.0 - saved["probability"], 2),
                    "explanation": saved["explanation"],
                }

        return render_template(
            "report.html",
            analysis=analysis,
            prediction=prediction_data,
        )

    @app.route("/report/download")
    def download_report():
        token = session["session_token"]
        analysis = None
        if session.get("current_analysis_id"):
            analysis = get_analysis(
                app.config["DATABASE_PATH"], session["current_analysis_id"], token
            )

        prediction_data = None
        if session.get("current_prediction_id"):
            saved = get_prediction(
                app.config["DATABASE_PATH"], session["current_prediction_id"], token
            )
            if saved:
                prediction_data = {
                    "model_name": saved["model_name"],
                    "inputs": saved["inputs"],
                    "predicted_class": saved["predicted_class"],
                    "predicted_label": (
                        "Elevated Delinquency Risk (Class 1)"
                        if saved["predicted_class"] == 1
                        else "Low Delinquency Risk (Class 0)"
                    ),
                    "risk_category": saved["risk_label"],
                    "default_probability": saved["probability"],
                    "repayment_probability": round(100.0 - saved["probability"], 2),
                    "explanation": saved["explanation"],
                }

        if not analysis and not prediction_data:
            flash(
                "Please analyze a transaction dataset or run an ML risk prediction before downloading a report.",
                "warning",
            )
            return redirect(url_for("report"))

        recommendations = analysis.get("recommendations") if analysis else None
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        pdf_filename = f"FinCred_AI_Report_{token[:8]}_{timestamp}.pdf"
        pdf_path = os.path.join(app.config["REPORTS_FOLDER"], pdf_filename)

        generate_pdf_report(
            output_path=pdf_path,
            analysis=analysis,
            recommendations=recommendations,
            prediction=prediction_data,
        )

        return send_file(
            pdf_path,
            as_attachment=True,
            download_name=f"FinCred_AI_Report_{timestamp}.pdf",
            mimetype="application/pdf",
        )

    @app.route("/api/health")
    def health_check():
        metadata = load_model_metadata()
        return jsonify(
            {
                "status": "ok",
                "ml_model_ready": metadata is not None,
                "selected_model": (
                    metadata["selected_model"]["name"] if metadata else None
                ),
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG", "1") == "1", host="127.0.0.1", port=5000)
