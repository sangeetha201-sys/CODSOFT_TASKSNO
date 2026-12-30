import os
import threading
import time
import cv2
import numpy as np


class CameraManager:
    """Thread-safe webcam manager with Windows DirectShow support and placeholder fallback."""

    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self._lock = threading.Lock()
        self._cap: cv2.VideoCapture | None = None
        self._running = False
        self._latest_frame: np.ndarray | None = None
        self._thread: threading.Thread | None = None
        self.active_session_id: int | None = None
        self.active_course_id: int | None = None
        self.camera_available = False

    def _open_capture(self) -> cv2.VideoCapture | None:
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(self.camera_index, backend)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, frame = cap.read()
                if ok and frame is not None:
                    self._latest_frame = frame
                    return cap
                cap.release()
            elif cap is not None:
                cap.release()
        return None

    def start(self, course_id: int | None = None, session_id: int | None = None) -> bool:
        with self._lock:
            self.active_course_id = course_id
            self.active_session_id = session_id
            if self._running and self.camera_available:
                return True

            if self._cap is not None:
                self._cap.release()
                self._cap = None

            cap = self._open_capture()
            if cap is not None:
                self._cap = cap
                self.camera_available = True
            else:
                self.camera_available = False

            if not self._running:
                self._running = True
                self._thread = threading.Thread(target=self._capture_loop, daemon=True)
                self._thread.start()
            return self.camera_available

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self.active_course_id = None
            self.active_session_id = None
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self.camera_available = False

    def is_running(self) -> bool:
        return self._running

    def _capture_loop(self) -> None:
        while self._running:
            if self._cap is not None and self._cap.isOpened():
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    with self._lock:
                        self._latest_frame = frame
                else:
                    time.sleep(0.05)
            else:
                time.sleep(0.2)

    def get_frame(self) -> np.ndarray:
        with self._lock:
            if self._latest_frame is not None and self.camera_available:
                return self._latest_frame.copy()
        return self._placeholder_frame()

    def capture_single_frame(self) -> tuple[bool, np.ndarray | None]:
        """Grab a single frame from the server webcam (even if stream is not running)."""
        with self._lock:
            if self._running and self.camera_available and self._latest_frame is not None:
                return True, self._latest_frame.copy()

            cap = self._open_capture()
            if cap is None:
                return False, None
            try:
                ok, frame = cap.read()
                return (True, frame) if (ok and frame is not None) else (False, None)
            finally:
                cap.release()

    def _placeholder_frame(self) -> np.ndarray:
        frame = np.zeros((420, 720, 3), dtype=np.uint8)
        frame[:] = (22, 27, 38)
        cv2.rectangle(frame, (20, 20), (700, 400), (56, 70, 96), 2)
        status = "LIVE SESSION ACTIVE (Browser/Upload Mode)" if self._running else "CAMERA STANDBY"
        cv2.putText(
            frame,
            status,
            (110, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (100, 210, 255),
            2,
        )
        cv2.putText(
            frame,
            "No server webcam detected or open in another app.",
            (130, 230),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (180, 195, 215),
            1,
        )
        return frame
