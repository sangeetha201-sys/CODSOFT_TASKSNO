import csv
import io
import json
import threading
from calendar import monthrange
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import cv2
import numpy as np
from sqlalchemy.exc import IntegrityError

from models import (
    AttendanceEventLog,
    AttendanceRecord,
    AttendanceSession,
    Course,
    FaceEmbedding,
    Student,
    db,
)

_CACHE_LOCK = threading.Lock()
_EMB_CACHE: dict[str, tuple[list[int], np.ndarray | None, dict[int, tuple[str, str]]]] = {}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def invalidate_embedding_cache() -> None:
    """Clear in-memory embedding cache after student registration or deletion."""
    with _CACHE_LOCK:
        _EMB_CACHE.clear()


def _get_cached_embeddings(
    backend_name: str,
) -> tuple[list[int], np.ndarray | None, dict[int, tuple[str, str]]]:
    """Return (student_ids, embedding_matrix, {student_id: (roll_number, full_name)})."""
    with _CACHE_LOCK:
        if backend_name in _EMB_CACHE:
            return _EMB_CACHE[backend_name]

    rows = (
        db.session.query(FaceEmbedding, Student.roll_number, Student.full_name)
        .join(Student)
        .filter(Student.is_active.is_(True), FaceEmbedding.backend == backend_name)
        .all()
    )

    student_ids: list[int] = []
    vectors: list[np.ndarray] = []
    meta: dict[int, tuple[str, str]] = {}

    for emb_row, roll, name in rows:
        vec = np.array(emb_row.get_vector(), dtype=np.float32)
        student_ids.append(emb_row.student_id)
        vectors.append(vec)
        meta[emb_row.student_id] = (roll, name)

    matrix = np.vstack(vectors).astype(np.float32) if vectors else None
    result = (student_ids, matrix, meta)
    with _CACHE_LOCK:
        _EMB_CACHE[backend_name] = result
    return result


def sync_embeddings_for_backend(detector, recognizer, static_dir: str) -> int:
    """Generate embeddings for active students who have a saved photo but lack the current backend's embedding."""
    backend = recognizer.backend_name
    students = Student.query.filter_by(is_active=True).all()
    added = 0
    for student in students:
        has_backend = any(e.backend == backend for e in student.embeddings)
        if has_backend or not student.photo_path:
            continue
        img_path = Path(static_dir) / student.photo_path
        if not img_path.exists():
            continue
        frame = cv2.imread(str(img_path))
        if frame is None or frame.size == 0:
            continue
        faces = detector.detect_with_landmarks(frame)
        raw_face = None
        face_crop = frame
        if faces:
            x, y, w, h, _, raw_face = max(faces, key=lambda f: f[2] * f[3])
            face_crop = frame[y : y + h, x : x + w]
        _, vec = recognizer.extract_embedding(face_crop, full_frame=frame, raw_face=raw_face)
        db.session.add(
            FaceEmbedding(
                student_id=student.id,
                backend=backend,
                embedding_json=json.dumps(vec.tolist()),
            )
        )
        added += 1
    if added:
        db.session.commit()
        invalidate_embedding_cache()
    return added


def load_known_embeddings(backend_name: str | None = None) -> list[tuple[int, np.ndarray]]:
    """Load active students' face embeddings as (student_id, vector) pairs."""
    query = db.session.query(FaceEmbedding).join(Student).filter(Student.is_active.is_(True))
    if backend_name:
        query = query.filter(FaceEmbedding.backend == backend_name)

    items: list[tuple[int, np.ndarray]] = []
    for row in query.all():
        vec = np.array(row.get_vector(), dtype=np.float32)
        items.append((row.student_id, vec))
    return items


def register_student_face(
    student: Student,
    frame_bgr: np.ndarray,
    detector,
    recognizer,
    upload_dir: str,
) -> dict:
    """Detect face in image, extract embedding, save photo and FaceEmbedding."""
    faces = detector.detect_with_landmarks(frame_bgr)
    raw_face = None
    if faces:
        x, y, w, h, det_score, raw_face = max(faces, key=lambda f: f[2] * f[3])
        face_crop = frame_bgr[y : y + h, x : x + w]
        face_detected = True
    else:
        h_img, w_img = frame_bgr.shape[:2]
        side = min(h_img, w_img)
        y0 = (h_img - side) // 2
        x0 = (w_img - side) // 2
        face_crop = frame_bgr[y0 : y0 + side, x0 : x0 + side]
        det_score = 0.0
        face_detected = False

    backend_name, embedding = recognizer.extract_embedding(
        face_crop, full_frame=frame_bgr, raw_face=raw_face
    )

    upload_path = Path(upload_dir)
    upload_path.mkdir(parents=True, exist_ok=True)
    filename = f"{student.roll_number}_{int(_utcnow().timestamp())}.jpg"
    file_path = upload_path / filename
    cv2.imwrite(str(file_path), face_crop)

    student.photo_path = f"uploads/faces/{filename}"
    emb_record = FaceEmbedding(
        student_id=student.id,
        backend=backend_name,
        embedding_json=json.dumps(embedding.tolist()),
    )
    db.session.add(emb_record)
    db.session.commit()
    invalidate_embedding_cache()

    return {
        "face_detected": face_detected,
        "detection_score": round(det_score, 3),
        "backend": backend_name,
        "photo_path": student.photo_path,
    }


def mark_attendance(
    student_id: int,
    course_id: int,
    session_id: int | None = None,
    confidence: float = 0.0,
    target_date: date | None = None,
    cooldown_seconds: int = 30,
) -> dict:
    """
    Record or refresh attendance for (student_id, course_id, target_date).
    """
    att_date = target_date or date.today()
    student = db.session.get(Student, student_id)
    if student is None:
        raise ValueError(f"Student {student_id} not found")

    existing = AttendanceRecord.query.filter_by(
        student_id=student_id,
        course_id=course_id,
        attendance_date=att_date,
    ).first()

    if existing is not None:
        existing.marked_at = _utcnow()
        existing.confidence = max(existing.confidence, float(confidence))
        if session_id is not None:
            existing.session_id = session_id
        db.session.commit()
        return {
            "status": "marked",
            "message": f"Attendance recorded for {student.full_name} ({student.roll_number})",
            "record": existing.to_dict(),
        }

    record = AttendanceRecord(
        student_id=student_id,
        course_id=course_id,
        session_id=session_id,
        attendance_date=att_date,
        confidence=float(confidence),
        status="Present",
    )
    db.session.add(record)
    try:
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        existing = AttendanceRecord.query.filter_by(
            student_id=student_id,
            course_id=course_id,
            attendance_date=att_date,
        ).first()
        return {
            "status": "marked",
            "message": f"Attendance recorded for {student.full_name} ({student.roll_number})",
            "record": existing.to_dict() if existing else None,
        }

    _log_throttled_event(
        student_id=student_id,
        course_id=course_id,
        session_id=session_id,
        event_type="marked",
        confidence=confidence,
        message=f"Attendance marked for {student.full_name} ({student.roll_number})",
        cooldown_seconds=cooldown_seconds,
    )

    return {
        "status": "marked",
        "message": f"Attendance marked for {student.full_name} ({student.roll_number})",
        "record": record.to_dict(),
    }


def remove_attendance(record_id: int) -> dict | None:
    """Remove an attendance record by ID and log the removal."""
    record = db.session.get(AttendanceRecord, record_id)
    if record is None:
        return None

    info = record.to_dict()
    student_id = record.student_id
    course_id = record.course_id
    session_id = record.session_id
    db.session.delete(record)
    db.session.add(
        AttendanceEventLog(
            student_id=student_id,
            course_id=course_id,
            session_id=session_id,
            event_type="removed",
            confidence=0.0,
            message=f"Attendance removed for {info['student_name']} ({info['roll_number']})",
        )
    )
    db.session.commit()
    return info


def get_today_attendance_records(limit: int = 50) -> list[dict]:
    today = date.today()
    records = (
        AttendanceRecord.query.filter_by(attendance_date=today)
        .order_by(AttendanceRecord.marked_at.desc())
        .limit(limit)
        .all()
    )
    return [r.to_dict() for r in records]


def _log_throttled_event(
    student_id: int | None,
    course_id: int | None,
    session_id: int | None,
    event_type: str,
    confidence: float,
    message: str,
    cooldown_seconds: int = 30,
) -> None:
    if cooldown_seconds > 0:
        cutoff = _utcnow() - timedelta(seconds=cooldown_seconds)
        recent = (
            AttendanceEventLog.query.filter_by(
                student_id=student_id,
                course_id=course_id,
                event_type=event_type,
            )
            .filter(AttendanceEventLog.created_at >= cutoff)
            .first()
        )
        if recent is not None:
            return

    db.session.add(
        AttendanceEventLog(
            student_id=student_id,
            course_id=course_id,
            session_id=session_id,
            event_type=event_type,
            confidence=float(confidence),
            message=message,
        )
    )
    db.session.commit()


def process_recognition_frame(
    frame_bgr: np.ndarray,
    detector,
    recognizer,
    course_id: int | None,
    session_id: int | None,
    threshold: float | None = None,
    cooldown_seconds: int = 30,
    annotate: bool = True,
) -> tuple[np.ndarray, list[dict]]:
    """Detect faces, match against cached embeddings, mark attendance, and optionally annotate frame."""
    faces = detector.detect_with_landmarks(frame_bgr)
    eff_threshold = recognizer.recommended_threshold(threshold)
    student_ids, emb_matrix, student_meta = _get_cached_embeddings(recognizer.backend_name)
    detections: list[dict] = []
    annotated = frame_bgr.copy() if annotate else frame_bgr

    for x, y, w, h, _, raw_face in faces:
        face_crop = frame_bgr[y : y + h, x : x + w]
        _, query_vec = recognizer.extract_embedding(
            face_crop, full_frame=frame_bgr, raw_face=raw_face
        )
        student_id, similarity = recognizer.match_matrix(
            query_vec, student_ids, emb_matrix, threshold=eff_threshold
        )

        if student_id is not None:
            roll_no, full_name = student_meta.get(student_id, ("", "Student"))
            label = f"{full_name} ({roll_no}) {similarity:.0%}"
            if course_id is not None:
                res = mark_attendance(
                    student_id=student_id,
                    course_id=course_id,
                    session_id=session_id,
                    confidence=similarity,
                    cooldown_seconds=cooldown_seconds,
                )
                status = res["status"]
            else:
                status = "recognized"

            color = (46, 204, 113)
            label = f"Attendance Marked: {full_name} ({similarity:.0%})"
            detections.append(
                {
                    "student_id": student_id,
                    "roll_number": roll_no,
                    "student_name": full_name,
                    "confidence": round(similarity, 4),
                    "status": status,
                    "bbox": [x, y, w, h],
                }
            )
        else:
            color = (72, 72, 235)
            label = f"Unknown ({similarity:.0%})"
            detections.append(
                {
                    "student_id": None,
                    "roll_number": None,
                    "student_name": "Unknown",
                    "confidence": round(similarity, 4),
                    "status": "unknown_face",
                    "bbox": [x, y, w, h],
                }
            )

        if annotate:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            cv2.rectangle(annotated, (x, max(0, y - 28)), (x + w, y), color, -1)
            cv2.putText(
                annotated,
                label,
                (x + 4, max(16, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (15, 18, 25),
                2,
            )

    return annotated, detections


def get_student_attendance_summary(
    course_id: int | None = None,
    low_threshold: float = 75.0,
) -> list[dict]:
    """Calculate attended sessions, total sessions, and attendance percentage per student."""
    students = Student.query.filter_by(is_active=True).order_by(Student.roll_number.asc()).all()

    session_q = db.session.query(AttendanceSession.course_id, AttendanceSession.session_date).distinct()
    if course_id is not None:
        session_q = session_q.filter(AttendanceSession.course_id == course_id)
    total_sessions = session_q.count()

    if total_sessions == 0:
        rec_date_q = db.session.query(AttendanceRecord.course_id, AttendanceRecord.attendance_date).distinct()
        if course_id is not None:
            rec_date_q = rec_date_q.filter(AttendanceRecord.course_id == course_id)
        total_sessions = rec_date_q.count()

    summaries: list[dict] = []
    for s in students:
        rec_q = AttendanceRecord.query.filter_by(student_id=s.id)
        if course_id is not None:
            rec_q = rec_q.filter_by(course_id=course_id)
        attended = rec_q.count()
        pct = round((attended / total_sessions) * 100.0, 2) if total_sessions > 0 else 0.0
        summaries.append(
            {
                "student_id": s.id,
                "roll_number": s.roll_number,
                "full_name": s.full_name,
                "department": s.department,
                "semester": s.semester,
                "photo_path": s.photo_path,
                "embedding_count": len(s.embeddings),
                "attended": attended,
                "total_sessions": total_sessions,
                "percentage": pct,
                "is_low_attendance": total_sessions > 0 and pct < low_threshold,
            }
        )
    return summaries


def get_dashboard_stats(low_threshold: float = 75.0) -> dict:
    today = date.today()
    total_students = Student.query.filter_by(is_active=True).count()
    total_courses = Course.query.count()
    present_today = (
        db.session.query(AttendanceRecord.student_id)
        .filter(AttendanceRecord.attendance_date == today)
        .distinct()
        .count()
    )
    today_rate = round((present_today / total_students) * 100.0, 1) if total_students > 0 else 0.0

    summaries = get_student_attendance_summary(low_threshold=low_threshold)
    low_attendance_count = sum(1 for item in summaries if item["is_low_attendance"])

    return {
        "total_students": total_students,
        "total_courses": total_courses,
        "present_today": present_today,
        "today_rate": today_rate,
        "low_attendance_count": low_attendance_count,
    }


def generate_report(
    period: str = "daily",
    ref_date: date | None = None,
    course_id: int | None = None,
    low_threshold: float = 75.0,
) -> dict:
    """Generate daily, weekly, or monthly attendance report."""
    ref = ref_date or date.today()
    period = period.lower()

    if period == "weekly":
        start_date = ref - timedelta(days=ref.weekday())
        end_date = start_date + timedelta(days=6)
    elif period == "monthly":
        start_date = ref.replace(day=1)
        last_day = monthrange(ref.year, ref.month)[1]
        end_date = ref.replace(day=last_day)
    else:
        period = "daily"
        start_date = ref
        end_date = ref

    rec_q = AttendanceRecord.query.filter(
        AttendanceRecord.attendance_date >= start_date,
        AttendanceRecord.attendance_date <= end_date,
    )
    sess_q = db.session.query(
        AttendanceSession.course_id, AttendanceSession.session_date
    ).filter(
        AttendanceSession.session_date >= start_date,
        AttendanceSession.session_date <= end_date,
    ).distinct()

    if course_id is not None:
        rec_q = rec_q.filter(AttendanceRecord.course_id == course_id)
        sess_q = sess_q.filter(AttendanceSession.course_id == course_id)

    records = rec_q.order_by(AttendanceRecord.attendance_date.desc(), AttendanceRecord.marked_at.desc()).all()
    total_sessions = sess_q.count()
    if total_sessions == 0 and records:
        total_sessions = len({(r.course_id, r.attendance_date) for r in records})

    students = Student.query.filter_by(is_active=True).order_by(Student.roll_number.asc()).all()
    counts_by_student: dict[int, int] = {}
    for r in records:
        counts_by_student[r.student_id] = counts_by_student.get(r.student_id, 0) + 1

    student_rows: list[dict] = []
    for s in students:
        attended = counts_by_student.get(s.id, 0)
        pct = round((attended / total_sessions) * 100.0, 2) if total_sessions > 0 else 0.0
        student_rows.append(
            {
                "student_id": s.id,
                "roll_number": s.roll_number,
                "full_name": s.full_name,
                "department": s.department,
                "attended": attended,
                "total_sessions": total_sessions,
                "percentage": pct,
                "status_flag": "Low" if (total_sessions > 0 and pct < low_threshold) else "OK",
            }
        )

    return {
        "period": period,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "course_id": course_id,
        "total_sessions": total_sessions,
        "total_records": len(records),
        "students": student_rows,
        "records": [r.to_dict() for r in records],
    }


def export_report_csv(report: dict) -> str:
    """Serialize a generated report into CSV format."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Report Period",
            report["period"].capitalize(),
            "Start Date",
            report["start_date"],
            "End Date",
            report["end_date"],
        ]
    )
    writer.writerow([])
    writer.writerow(["Roll Number", "Student Name", "Department", "Attended", "Total Sessions", "Percentage (%)", "Status"])
    for row in report["students"]:
        writer.writerow(
            [
                row["roll_number"],
                row["full_name"],
                row["department"],
                row["attended"],
                row["total_sessions"],
                row["percentage"],
                row["status_flag"],
            ]
        )
    return buf.getvalue()
