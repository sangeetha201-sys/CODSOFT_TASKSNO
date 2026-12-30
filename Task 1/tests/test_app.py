import io
import os
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
import cv2
import numpy as np

from app import create_app
from models import AttendanceEventLog, AttendanceRecord, AttendanceSession, Course, Student, db
from services import generate_report, get_student_attendance_summary, invalidate_embedding_cache, mark_attendance


def _load_test_face_jpeg() -> bytes:
    """Load real sample portrait for YuNet+SFace end-to-end testing."""
    sample = Path(__file__).resolve().parent / "assets" / "sample_face.jpg"
    if sample.exists():
        return sample.read_bytes()
    rng = np.random.default_rng(1)
    img = np.full((180, 180, 3), 210, dtype=np.uint8)
    cv2.ellipse(img, (90, 90), (55, 70), 0, 0, 360, (170, 140, 120), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class SmartAttendanceTestCase(unittest.TestCase):
    def setUp(self):
        invalidate_embedding_cache()
        self.tmp_dir = tempfile.TemporaryDirectory()
        db_path = os.path.join(self.tmp_dir.name, "test.db")
        models_dir = str(Path(__file__).resolve().parent.parent / "models_cache")
        self.app = create_app(
            test_config={
                "TESTING": True,
                "SQLALCHEMY_DATABASE_URI": f"sqlite:///{db_path}",
                "UPLOAD_FOLDER": os.path.join(self.tmp_dir.name, "uploads"),
                "MODEL_FOLDER": models_dir,
                "EVENT_LOG_COOLDOWN_SECONDS": 0,
            }
        )
        self.client = self.app.test_client()

    def tearDown(self):
        invalidate_embedding_cache()
        with self.app.app_context():
            db.session.remove()
            db.engine.dispose()
        self.tmp_dir.cleanup()

    def _login(self):
        return self.client.post(
            "/login",
            data={"username": "admin", "password": "admin123"},
            follow_redirects=True,
        )

    def test_health_and_auth_redirect(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["face_backend"], "sface")

        dash = self.client.get("/")
        self.assertEqual(dash.status_code, 302)

        login_res = self._login()
        self.assertEqual(login_res.status_code, 200)
        self.assertIn(b"Classroom Monitoring Dashboard", login_res.data)

    def test_user_registration_and_login(self):
        reg_res = self.client.post(
            "/register",
            data={
                "full_name": "Sweety",
                "username": "sweety",
                "password": "mypassword",
                "confirm_password": "mypassword",
            },
            follow_redirects=True,
        )
        self.assertEqual(reg_res.status_code, 200)
        self.assertIn(b"Classroom Monitoring Dashboard", reg_res.data)
        self.assertIn(b"sweety", reg_res.data)

    def test_student_registration_fast_recognition_and_remove_attendance(self):
        self._login()
        face_bytes = _load_test_face_jpeg()

        res = self.client.post(
            "/api/students",
            data={
                "roll_number": "CS2026-101",
                "full_name": "Priya Nair",
                "department": "Computer Science",
                "semester": "6",
                "image": (io.BytesIO(face_bytes), "priya.jpg"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 201)
        student_data = res.get_json()["student"]
        self.assertEqual(student_data["roll_number"], "CS2026-101")
        self.assertEqual(student_data["embedding_count"], 1)

        sess_res = self.client.post("/api/session/start", json={})
        self.assertEqual(sess_res.status_code, 200)

        # Recognize frame via HTTP endpoint -> marks attendance
        rec1 = self.client.post(
            "/api/recognize_frame",
            data={"image": (io.BytesIO(face_bytes), "frame1.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(rec1.status_code, 200)
        det1 = rec1.get_json()["detections"]
        self.assertTrue(len(det1) >= 1)
        self.assertEqual(det1[0]["roll_number"], "CS2026-101")
        self.assertEqual(det1[0]["status"], "marked")

        # Second scan of same student -> cleanly refreshes without duplicate_blocked error
        rec2 = self.client.post(
            "/api/recognize_frame",
            data={"image": (io.BytesIO(face_bytes), "frame2.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(rec2.status_code, 200)
        det2 = rec2.get_json()["detections"]
        self.assertEqual(det2[0]["status"], "marked")
        self.assertEqual(len(rec2.get_json()["today_records"]), 1)

        record_id = rec2.get_json()["today_records"][0]["id"]

        # Remove attendance via DELETE /api/attendance/<id>
        del_res = self.client.delete(f"/api/attendance/{record_id}")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(len(del_res.get_json()["today_records"]), 0)

        with self.app.app_context():
            self.assertEqual(AttendanceRecord.query.count(), 0)
            self.assertEqual(
                AttendanceEventLog.query.filter_by(event_type="removed").count(), 1
            )

        stop_res = self.client.post("/api/session/stop")
        self.assertEqual(stop_res.status_code, 200)

    def test_percentage_and_daily_weekly_monthly_reports(self):
        self._login()
        with self.app.app_context():
            course = Course.query.first()
            s1 = Student(roll_number="CS01", full_name="Student One", department="CS")
            s2 = Student(roll_number="CS02", full_name="Student Two", department="CS")
            db.session.add_all([s1, s2])
            db.session.commit()

            today = date.today()
            yesterday = today - timedelta(days=1)

            db.session.add_all(
                [
                    AttendanceSession(course_id=course.id, session_date=today, is_active=False),
                    AttendanceSession(course_id=course.id, session_date=yesterday, is_active=False),
                ]
            )
            db.session.commit()

            mark_attendance(s1.id, course.id, confidence=0.91, target_date=today)
            mark_attendance(s1.id, course.id, confidence=0.90, target_date=yesterday)
            mark_attendance(s2.id, course.id, confidence=0.89, target_date=today)

            summaries = get_student_attendance_summary(course_id=course.id)
            by_roll = {x["roll_number"]: x for x in summaries}
            self.assertEqual(by_roll["CS01"]["percentage"], 100.0)
            self.assertFalse(by_roll["CS01"]["is_low_attendance"])
            self.assertEqual(by_roll["CS02"]["percentage"], 50.0)
            self.assertTrue(by_roll["CS02"]["is_low_attendance"])

            daily = generate_report("daily", ref_date=today, course_id=course.id)
            weekly = generate_report("weekly", ref_date=today, course_id=course.id)
            monthly = generate_report("monthly", ref_date=today, course_id=course.id)
            self.assertEqual(daily["total_records"], 2)
            self.assertEqual(weekly["total_records"], 3)
            self.assertEqual(monthly["total_records"], 3)

        csv_res = self.client.get("/api/reports?period=monthly&format=csv")
        self.assertEqual(csv_res.status_code, 200)
        self.assertIn("text/csv", csv_res.content_type)
        self.assertIn(b"Student One", csv_res.data)


if __name__ == "__main__":
    unittest.main()
