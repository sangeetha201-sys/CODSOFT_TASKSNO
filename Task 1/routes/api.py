import base64
from datetime import date, datetime
import cv2
import numpy as np
from flask import Blueprint, Response, current_app, jsonify, request
from flask_login import login_required

from models import AttendanceEventLog, AttendanceSession, Course, Student, db, utcnow
from services import (
    export_report_csv,
    generate_report,
    get_dashboard_stats,
    get_student_attendance_summary,
    get_today_attendance_records,
    invalidate_embedding_cache,
    process_recognition_frame,
    register_student_face,
    remove_attendance,
)

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _decode_image_from_request() -> np.ndarray | None:
    """Decode BGR numpy image from multipart 'image' file or JSON/form 'image_base64'."""
    if "image" in request.files and request.files["image"].filename:
        raw = request.files["image"].read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    b64 = None
    if request.is_json:
        b64 = (request.get_json(silent=True) or {}).get("image_base64")
    else:
        b64 = request.form.get("image_base64")

    if b64:
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    return None


@api_bp.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "db_type": current_app.config["DB_TYPE"],
            "face_backend": current_app.extensions["face_recognizer"].backend_name,
        }
    )


@api_bp.route("/stats", methods=["GET"])
@login_required
def stats():
    low_thresh = current_app.config["LOW_ATTENDANCE_THRESHOLD"]
    data = get_dashboard_stats(low_threshold=low_thresh)
    active = AttendanceSession.query.filter_by(is_active=True).order_by(AttendanceSession.id.desc()).first()
    events = AttendanceEventLog.query.order_by(AttendanceEventLog.created_at.desc()).limit(15).all()
    return jsonify(
        {
            "stats": data,
            "active_session": active.to_dict() if active else None,
            "recent_events": [e.to_dict() for e in events],
            "today_records": get_today_attendance_records(),
            "camera_running": current_app.extensions["camera_manager"].is_running(),
            "camera_available": current_app.extensions["camera_manager"].camera_available,
        }
    )


@api_bp.route("/session/start", methods=["POST"])
@login_required
def start_session():
    payload = request.get_json(silent=True) or {}
    course_id = payload.get("course_id") or request.form.get("course_id", type=int)
    if not course_id:
        first_course = Course.query.order_by(Course.id.asc()).first()
        if not first_course:
            return jsonify({"error": "No course found. Create a course first."}), 400
        course_id = first_course.id

    course = db.session.get(Course, int(course_id))
    if not course:
        return jsonify({"error": "Course not found"}), 404

    # Close any prior active sessions
    AttendanceSession.query.filter_by(is_active=True).update({"is_active": False, "ended_at": utcnow()})
    session = AttendanceSession(
        course_id=course.id,
        session_date=date.today(),
        camera_source=f"webcam:{current_app.config['CAMERA_INDEX']}",
        is_active=True,
    )
    db.session.add(session)
    db.session.commit()

    cam_ok = current_app.extensions["camera_manager"].start(
        course_id=course.id, session_id=session.id
    )
    return jsonify(
        {
            "session": session.to_dict(),
            "camera_available": cam_ok,
            "message": "Attendance session started.",
        }
    )


@api_bp.route("/camera/snapshot", methods=["GET"])
@login_required
def camera_snapshot():
    """Capture a single frame from the server webcam and return it as a base64 JPEG."""
    camera = current_app.extensions["camera_manager"]
    ok, frame = camera.capture_single_frame()
    if not ok or frame is None:
        return jsonify(
            {
                "error": (
                    "Server webcam is not available. Make sure a camera is connected and not "
                    "in use by another application, or use Browser Webcam on http://127.0.0.1:5000."
                )
            }
        ), 503

    enc_ok, buf = cv2.imencode(".jpg", frame)
    if not enc_ok:
        return jsonify({"error": "Failed to encode webcam frame."}), 500

    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    return jsonify({"image_base64": b64})


@api_bp.route("/session/stop", methods=["POST"])
@login_required
def stop_session():
    AttendanceSession.query.filter_by(is_active=True).update({"is_active": False, "ended_at": utcnow()})
    db.session.commit()
    current_app.extensions["camera_manager"].stop()
    return jsonify({"message": "Attendance session stopped."})


@api_bp.route("/recognize_frame", methods=["POST"])
@login_required
def recognize_frame():
    frame = _decode_image_from_request()
    if frame is None:
        return jsonify({"error": "Valid image or image_base64 is required"}), 400

    active = AttendanceSession.query.filter_by(is_active=True).order_by(AttendanceSession.id.desc()).first()
    course_id = request.form.get("course_id", type=int)
    return_image = True
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        course_id = payload.get("course_id") or course_id
        return_image = payload.get("return_image", True)

    session_id = active.id if active else None
    if course_id is None and active is not None:
        course_id = active.course_id
    if course_id is None:
        first_course = Course.query.order_by(Course.id.asc()).first()
        course_id = first_course.id if first_course else None

    detector = current_app.extensions["face_detector"]
    recognizer = current_app.extensions["face_recognizer"]
    annotated, detections = process_recognition_frame(
        frame,
        detector=detector,
        recognizer=recognizer,
        course_id=course_id,
        session_id=session_id,
        threshold=current_app.config["RECOGNITION_THRESHOLD"],
        cooldown_seconds=current_app.config.get("EVENT_LOG_COOLDOWN_SECONDS", 30),
        annotate=bool(return_image),
    )

    annotated_b64 = None
    if return_image:
        ok, buf = cv2.imencode(".jpg", annotated)
        if ok:
            annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    h_img, w_img = frame.shape[:2]
    return jsonify(
        {
            "detections": detections,
            "frame_size": [w_img, h_img],
            "annotated_image": annotated_b64,
            "stats": get_dashboard_stats(current_app.config["LOW_ATTENDANCE_THRESHOLD"]),
            "today_records": get_today_attendance_records(),
        }
    )


@api_bp.route("/students", methods=["GET"])
@login_required
def list_students():
    return jsonify(
        {
            "students": get_student_attendance_summary(
                low_threshold=current_app.config["LOW_ATTENDANCE_THRESHOLD"]
            )
        }
    )


@api_bp.route("/students", methods=["POST"])
@login_required
def create_student():
    data = request.get_json(silent=True) if request.is_json else request.form
    roll_number = (data.get("roll_number") or "").strip()
    full_name = (data.get("full_name") or "").strip()
    email = (data.get("email") or "").strip()
    department = (data.get("department") or "Computer Science").strip()
    semester = (data.get("semester") or "1").strip()

    if not roll_number or not full_name:
        return jsonify({"error": "Roll number and full name are required."}), 400

    if Student.query.filter_by(roll_number=roll_number).first():
        return jsonify({"error": f"Roll number {roll_number} already exists."}), 409

    frame = _decode_image_from_request()
    if frame is None:
        return jsonify({"error": "A face photo or webcam snapshot is required."}), 400

    student = Student(
        roll_number=roll_number,
        full_name=full_name,
        email=email,
        department=department,
        semester=semester,
    )
    db.session.add(student)
    db.session.commit()

    meta = register_student_face(
        student=student,
        frame_bgr=frame,
        detector=current_app.extensions["face_detector"],
        recognizer=current_app.extensions["face_recognizer"],
        upload_dir=current_app.config["UPLOAD_FOLDER"],
    )
    return jsonify({"student": student.to_dict(), "face_meta": meta}), 201


@api_bp.route("/attendance/<int:record_id>", methods=["DELETE"])
@login_required
def delete_attendance(record_id: int):
    removed = remove_attendance(record_id)
    if not removed:
        return jsonify({"error": "Attendance record not found."}), 404
    return jsonify(
        {
            "message": f"Removed attendance for {removed['student_name']} ({removed['roll_number']}).",
            "removed": removed,
            "stats": get_dashboard_stats(current_app.config["LOW_ATTENDANCE_THRESHOLD"]),
            "today_records": get_today_attendance_records(),
        }
    )


@api_bp.route("/students/<int:student_id>", methods=["DELETE"])
@login_required
def delete_student(student_id: int):
    student = db.session.get(Student, student_id)
    if not student:
        return jsonify({"error": "Student not found"}), 404
    db.session.delete(student)
    db.session.commit()
    invalidate_embedding_cache()
    return jsonify({"message": "Student deleted."})


@api_bp.route("/courses", methods=["GET", "POST"])
@login_required
def courses():
    if request.method == "GET":
        return jsonify({"courses": [c.to_dict() for c in Course.query.order_by(Course.code.asc()).all()]})

    data = request.get_json(silent=True) or request.form
    code = (data.get("code") or "").strip().upper()
    name = (data.get("name") or "").strip()
    instructor = (data.get("instructor") or "").strip()
    if not code or not name:
        return jsonify({"error": "Course code and name are required."}), 400
    if Course.query.filter_by(code=code).first():
        return jsonify({"error": f"Course {code} already exists."}), 409

    course = Course(code=code, name=name, instructor=instructor)
    db.session.add(course)
    db.session.commit()
    return jsonify({"course": course.to_dict()}), 201


@api_bp.route("/reports", methods=["GET"])
@login_required
def reports_api():
    period = request.args.get("period", "daily").lower()
    date_str = request.args.get("date", date.today().isoformat())
    course_id = request.args.get("course_id", type=int)
    fmt = request.args.get("format", "json").lower()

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

    if fmt == "csv":
        csv_data = export_report_csv(report)
        filename = f"attendance_{report['period']}_{report['start_date']}.csv"
        return Response(
            csv_data,
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )

    return jsonify(report)
