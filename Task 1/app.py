from pathlib import Path
from flask import Flask
from flask_login import LoginManager

from config import Config
from face_engine import CameraManager, FaceDetector, FaceRecognizer
from face_engine.model_loader import ensure_models
from models import AdminUser, Course, bcrypt, db
from routes import api_bp, auth_bp, dashboard_bp


def create_app(config_class: type[Config] | None = None, test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class or Config)
    if test_config:
        app.config.update(test_config)

    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["MODEL_FOLDER"]).mkdir(parents=True, exist_ok=True)
    if not app.config.get("TESTING"):
        ensure_models(app.config["MODEL_FOLDER"])

    db.init_app(app)
    bcrypt.init_app(app)

    login_manager = LoginManager()
    login_manager.login_view = "auth.login"
    login_manager.login_message_category = "warning"
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id: str):
        return db.session.get(AdminUser, int(user_id))

    app.extensions["face_detector"] = FaceDetector(model_dir=app.config["MODEL_FOLDER"])
    app.extensions["face_recognizer"] = FaceRecognizer(
        backend=app.config["FACE_BACKEND"],
        model_dir=app.config["MODEL_FOLDER"],
    )
    app.extensions["camera_manager"] = CameraManager(camera_index=app.config["CAMERA_INDEX"])

    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(api_bp)

    with app.app_context():
        _ensure_mysql_database(app)
        db.create_all()
        _seed_defaults(app)
        from services import sync_embeddings_for_backend

        sync_embeddings_for_backend(
            app.extensions["face_detector"],
            app.extensions["face_recognizer"],
            app.static_folder,
        )

    return app


def _ensure_mysql_database(app: Flask) -> None:
    """Create the target MySQL database if DB_TYPE=mysql and it does not exist yet."""
    if app.config.get("DB_TYPE") != "mysql":
        return
    try:
        import pymysql

        conn = pymysql.connect(
            host=app.config["MYSQL_HOST"],
            port=app.config["MYSQL_PORT"],
            user=app.config["MYSQL_USER"],
            password=app.config["MYSQL_PASSWORD"],
            charset="utf8mb4",
        )
        try:
            with conn.cursor() as cur:
                db_name = app.config["MYSQL_DATABASE"].replace("`", "")
                cur.execute(
                    f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                    "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        # Let SQLAlchemy surface any connection error with full context
        pass


def _seed_defaults(app: Flask) -> None:
    admin_user = app.config.get("DEFAULT_ADMIN_USER", "admin")
    admin_pass = app.config.get("DEFAULT_ADMIN_PASS", "admin123")
    if not AdminUser.query.filter_by(username=admin_user).first():
        admin = AdminUser(username=admin_user, full_name="System Administrator")
        admin.set_password(admin_pass)
        db.session.add(admin)

    if Course.query.count() == 0:
        db.session.add_all(
            [
                Course(code="CS101", name="Artificial Intelligence & Vision", instructor="Dr. A. Sharma"),
                Course(code="CS204", name="Database Management Systems", instructor="Prof. R. Patel"),
            ]
        )
    db.session.commit()


if __name__ == "__main__":
    import os

    application = create_app()
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5000"))
    application.run(host=host, port=port, debug=False, threaded=True)
