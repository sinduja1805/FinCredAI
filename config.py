import os
import secrets


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
os.makedirs(INSTANCE_DIR, exist_ok=True)


def _get_or_create_secret_key() -> str:
    """Load secret key from environment or persist a local instance key."""
    env_key = os.environ.get("FINCRED_SECRET_KEY")
    if env_key:
        return env_key

    key_path = os.path.join(INSTANCE_DIR, "secret_key")
    if os.path.exists(key_path):
        with open(key_path, "r", encoding="utf-8") as fh:
            stored = fh.read().strip()
            if stored:
                return stored

    generated = secrets.token_hex(32)
    with open(key_path, "w", encoding="utf-8") as fh:
        fh.write(generated)
    return generated


class Config:
    """Application configuration settings for FinCred AI."""

    SECRET_KEY = _get_or_create_secret_key()
    BASE_DIR = BASE_DIR
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    REPORTS_FOLDER = os.path.join(BASE_DIR, "reports")
    DATASETS_FOLDER = os.path.join(BASE_DIR, "datasets")
    SAVED_MODEL_DIR = os.path.join(BASE_DIR, "models", "saved_model")
    DATABASE_PATH = os.path.join(INSTANCE_DIR, "fincred.db")

    ALLOWED_EXTENSIONS = {"csv", "xlsx"}
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB upload cap

    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    @classmethod
    def ensure_directories(cls) -> None:
        """Create required runtime directories if they do not exist."""
        for folder in (
            cls.UPLOAD_FOLDER,
            cls.REPORTS_FOLDER,
            cls.DATASETS_FOLDER,
            cls.SAVED_MODEL_DIR,
            INSTANCE_DIR,
        ):
            os.makedirs(folder, exist_ok=True)
