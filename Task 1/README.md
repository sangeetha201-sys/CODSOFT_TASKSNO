# Smart AI Attendance & Classroom Monitoring System

An AI-powered classroom attendance application using **Python, OpenCV, FaceNet/ArcFace (with pluggable OpenCV fallback), Flask, and MySQL** (plus zero-config SQLite fallback for local development).

## Key Features
- **Live Face Detection through Webcam**: Real-time MJPEG stream (`/video_feed`) and browser `getUserMedia` + snapshot scanning (`/api/recognize_frame`).
- **Student Registration & Face Recognition**: Extracts and stores L2-normalized facial embeddings (`FaceNet`, `ArcFace`, `SFace`, or zero-dependency `OpenCV HOG+Spatial` fallback).
- **Automatic Attendance Marking**: Recognizes registered students during active classroom sessions and records attendance with confidence scores.
- **Duplicate Attendance Detection**: Enforces unique `(student_id, course_id, attendance_date)` constraints and logs `duplicate_blocked` events in real time.
- **Student Attendance Percentage**: Computes per-student attendance percentages and flags students below 75%.
- **Daily, Weekly & Monthly Reports**: Interactive reporting dashboard (`/reports`) and JSON/CSV export (`/api/reports?period=daily|weekly|monthly&format=csv`).
- **Admin Dashboard**: Authenticated Flask-Login admin portal with live KPIs, session controls, real-time event feed, student management, and reports.

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **(Optional) Configure MySQL**:
   - Run `schema.sql` in MySQL to create the `smart_attendance` database.
   - Copy `.env.example` to `.env` and set `DB_TYPE=mysql` along with your MySQL credentials.
   - By default (`DB_TYPE=sqlite`), the app runs out-of-the-box with zero database setup.
3. **Run the application**:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` and sign in with `admin` / `admin123`.

## Running Tests
```bash
python -m unittest discover -s tests -v
```
