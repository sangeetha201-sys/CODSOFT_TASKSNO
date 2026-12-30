import os
from pathlib import Path
from urllib.parse import quote_plus

BASE_DIR = Path(__file__).resolve().parent


def _load_dotenv() -> None:
    """Load key=value pairs from .env if present without requiring python-dotenv."""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv()


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-smart-attendance-secret-key")
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    DB_TYPE = os.getenv("DB_TYPE", "sqlite").lower()
    MYSQL_HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
    MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
    MYSQL_USER = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "smart_attendance")

    if DB_TYPE == "mysql":
        encoded_user = quote_plus(MYSQL_USER)
        encoded_pass = quote_plus(MYSQL_PASSWORD)
        SQLALCHEMY_DATABASE_URI = (
            f"mysql+pymysql://{encoded_user}:{encoded_pass}"
            f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4"
        )
    else:
        db_file = BASE_DIR / "instance" / "smart_attendance.db"
        db_file.parent.mkdir(parents=True, exist_ok=True)
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{db_file.as_posix()}"

    UPLOAD_FOLDER = str(BASE_DIR / "static" / "uploads" / "faces")
    MODEL_FOLDER = str(BASE_DIR / "models_cache")

    FACE_BACKEND = os.getenv("FACE_BACKEND", "auto").lower()
    RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", "0.38"))
    EVENT_LOG_COOLDOWN_SECONDS = int(os.getenv("EVENT_LOG_COOLDOWN_SECONDS", "30"))
    CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
    LOW_ATTENDANCE_THRESHOLD = float(os.getenv("LOW_ATTENDANCE_THRESHOLD", "75.0"))

    DEFAULT_ADMIN_USER = os.getenv("DEFAULT_ADMIN_USER", "admin")
    DEFAULT_ADMIN_PASS = os.getenv("DEFAULT_ADMIN_PASS", "admin123")
