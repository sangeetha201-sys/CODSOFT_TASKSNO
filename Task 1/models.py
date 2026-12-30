import json
from datetime import date, datetime, timezone
from flask_bcrypt import Bcrypt
from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()
bcrypt = Bcrypt()


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class AdminUser(UserMixin, db.Model):
    __tablename__ = "admin_users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    full_name = db.Column(db.String(120), nullable=False, default="Administrator")
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    def set_password(self, password: str) -> None:
        self.password_hash = bcrypt.generate_password_hash(password).decode("utf-8")

    def check_password(self, password: str) -> bool:
        return bcrypt.check_password_hash(self.password_hash, password)


class Course(db.Model):
    __tablename__ = "courses"

    id = db.Column(db.Integer, primary_key=True)
    code = db.Column(db.String(32), unique=True, nullable=False)
    name = db.Column(db.String(150), nullable=False)
    instructor = db.Column(db.String(120), default="")
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    sessions = db.relationship("AttendanceSession", back_populates="course", lazy="dynamic")
    records = db.relationship("AttendanceRecord", back_populates="course", lazy="dynamic")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "code": self.code,
            "name": self.name,
            "instructor": self.instructor,
        }


class Student(db.Model):
    __tablename__ = "students"

    id = db.Column(db.Integer, primary_key=True)
    roll_number = db.Column(db.String(40), unique=True, nullable=False, index=True)
    full_name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(150), default="")
    department = db.Column(db.String(100), default="Computer Science")
    semester = db.Column(db.String(32), default="1")
    photo_path = db.Column(db.String(255), default="")
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    embeddings = db.relationship(
        "FaceEmbedding",
        back_populates="student",
        cascade="all, delete-orphan",
        lazy="select",
    )
    attendance_records = db.relationship(
        "AttendanceRecord",
        back_populates="student",
        cascade="all, delete-orphan",
        lazy="dynamic",
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "roll_number": self.roll_number,
            "full_name": self.full_name,
            "email": self.email,
            "department": self.department,
            "semester": self.semester,
            "photo_path": self.photo_path,
            "is_active": self.is_active,
            "embedding_count": len(self.embeddings),
            "created_at": self.created_at.isoformat(),
        }


class FaceEmbedding(db.Model):
    __tablename__ = "face_embeddings"

    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(
        db.Integer, db.ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True
    )
    backend = db.Column(db.String(40), nullable=False)
    embedding_json = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow)

    student = db.relationship("Student", back_populates="embeddings")

    def get_vector(self) -> list[float]:
        return json.loads(self.embedding_json)


class AttendanceSession(db.Model):
    __tablename__ = "attendance_sessions"

    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(
        db.Integer, db.ForeignKey("courses.id", ondelete="CASCADE"), nullable=False
    )
    session_date = db.Column(db.Date, nullable=False, default=date.today)
    started_at = db.Column(db.DateTime, nullable=False, default=utcnow)
    ended_at = db.Column(db.DateTime, nullable=True)
    camera_source = db.Column(db.String(64), default="webcam:0")
    is_active = db.Column(db.Boolean, nullable=False, default=True)

    course = db.relationship("Course", back_populates="sessions")
    records = db.relationship("AttendanceRecord", back_populates="session", lazy="dynamic")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "course_id": self.course_id,
            "course_code": self.course.code if self.course else "",
            "course_name": self.course.name if self.course else "",
            "session_date": self.session_date.isoformat(),
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "camera_source": self.camera_source,
            "is_active": self.is_active,
        }


class AttendanceRecord(db.Model):
    __tablename__ = "attendance_records"
    __table_args__ = (
        db.UniqueConstraint(
            "student_id", "course_id", "attendance_date", name="uq_student_course_date"
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(
        db.Integer, db.ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True
    )
    course_id = db.Column(
        db.Integer, db.ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    session_id = db.Column(
        db.Integer, db.ForeignKey("attendance_sessions.id", ondelete="SET NULL"), nullable=True
    )
    attendance_date = db.Column(db.Date, nullable=False, default=date.today, index=True)
    marked_at = db.Column(db.DateTime, nullable=False, default=utcnow)
    confidence = db.Column(db.Float, nullable=False, default=0.0)
    status = db.Column(db.String(20), nullable=False, default="Present")

    student = db.relationship("Student", back_populates="attendance_records")
    course = db.relationship("Course", back_populates="records")
    session = db.relationship("AttendanceSession", back_populates="records")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "student_id": self.student_id,
            "roll_number": self.student.roll_number if self.student else "",
            "student_name": self.student.full_name if self.student else "",
            "course_id": self.course_id,
            "course_code": self.course.code if self.course else "",
            "course_name": self.course.name if self.course else "",
            "session_id": self.session_id,
            "attendance_date": self.attendance_date.isoformat(),
            "marked_at": self.marked_at.isoformat(),
            "confidence": round(self.confidence, 4),
            "status": self.status,
        }


class AttendanceEventLog(db.Model):
    __tablename__ = "attendance_event_logs"

    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(
        db.Integer, db.ForeignKey("students.id", ondelete="SET NULL"), nullable=True
    )
    course_id = db.Column(db.Integer, nullable=True)
    session_id = db.Column(db.Integer, nullable=True)
    event_type = db.Column(db.String(32), nullable=False, index=True)
    confidence = db.Column(db.Float, nullable=False, default=0.0)
    message = db.Column(db.String(255), nullable=False, default="")
    created_at = db.Column(db.DateTime, nullable=False, default=utcnow, index=True)

    student = db.relationship("Student", lazy="joined")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "student_id": self.student_id,
            "roll_number": self.student.roll_number if self.student else None,
            "student_name": self.student.full_name if self.student else "Unknown",
            "course_id": self.course_id,
            "session_id": self.session_id,
            "event_type": self.event_type,
            "confidence": round(self.confidence, 4),
            "message": self.message,
            "created_at": self.created_at.isoformat(),
        }
