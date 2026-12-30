import time
from datetime import date, datetime
import cv2
from flask import Blueprint, Response, current_app, render_template, request
from flask_login import login_required

from models import AttendanceEventLog, AttendanceSession, Course
from services import (
    generate_report,
    get_dashboard_stats,
    get_student_attendance_summary,
    get_today_attendance_records,
    process_recognition_frame,
)

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
@login_required
def index():
    low_thresh = current_app.config["LOW_ATTENDANCE_THRESHOLD"]
    stats = get_dashboard_stats(low_threshold=low_thresh)
    courses = Course.query.order_by(Course.code.asc()).all()
    active_session = AttendanceSession.query.filter_by(is_active=True).order_by(AttendanceSession.id.desc()).first()
    recent_events = (
        AttendanceEventLog.query.order_by(AttendanceEventLog.created_at.desc()).limit(15).all()
    )
    today_records = get_today_attendance_records()
    summaries = get_student_attendance_summary(low_threshold=low_thresh)
    return render_template(
        "dashboard.html",
        stats=stats,
        courses=courses,
        active_session=active_session,
        recent_events=[e.to_dict() for e in recent_events],
        today_records=today_records,
        summaries=summaries,
        backend_name=current_app.extensions["face_recognizer"].backend_name,
    )


@dashboard_bp.route("/students")
@login_required
def students():
    low_thresh = current_app.config["LOW_ATTENDANCE_THRESHOLD"]
    summaries = get_student_attendance_summary(low_threshold=low_thresh)
    courses = Course.query.order_by(Course.code.asc()).all()
    return render_template("students.html", students=summaries, courses=courses)


@dashboard_bp.route("/reports")
@login_required
def reports():
    period = request.args.get("period", "daily").lower()
    date_str = request.args.get("date", date.today().isoformat())
    course_id = request.args.get("course_id", type=int)

    try:
        ref_date = datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        ref_date = date.today()

    report = generate_report(
        period=period,
        ref_date=ref_date,
        course_id=course_id,
        low_threshold=current_app.config["LOW_ATTENDANCE_THRESHOLD"],
    )
    courses = Course.query.order_by(Course.code.asc()).all()
    return render_template(
        "reports.html",
        report=report,
        courses=courses,
        selected_date=ref_date.isoformat(),
        selected_course_id=course_id,
    )


@dashboard_bp.route("/video_feed")
@login_required
def video_feed():
    app = current_app._get_current_object()

    def generate():
        camera = app.extensions["camera_manager"]
        detector = app.extensions["face_detector"]
        recognizer = app.extensions["face_recognizer"]
        threshold = app.config["RECOGNITION_THRESHOLD"]
        cooldown = app.config.get("EVENT_LOG_COOLDOWN_SECONDS", 30)

        while True:
            frame = camera.get_frame()
            if camera.is_running() and camera.camera_available:
                with app.app_context():
                    annotated, _ = process_recognition_frame(
                        frame,
                        detector=detector,
                        recognizer=recognizer,
                        course_id=camera.active_course_id,
                        session_id=camera.active_session_id,
                        threshold=threshold,
                        cooldown_seconds=cooldown,
                    )
            else:
                annotated = frame

            ok, buffer = cv2.imencode(".jpg", annotated)
            if ok:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
            time.sleep(0.05)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")
