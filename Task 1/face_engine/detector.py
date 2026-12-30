from pathlib import Path
import cv2
import numpy as np


class FaceDetector:
    """
    Fast face detector supporting:
      1. OpenCV YuNet ONNX (with 5-point facial landmarks for SFace alignment)
      2. OpenCV Haar Cascade (fallback)
      3. Salient contour portrait fallback
    Resizes large frames internally for high-speed CPU inference.
    """

    def __init__(self, model_dir: str | None = None, min_face_size: int = 36, max_det_width: int = 480):
        self.min_face_size = min_face_size
        self.max_det_width = max_det_width
        self.yunet = None
        self.haar: cv2.CascadeClassifier | None = None

        search_dirs = []
        if model_dir:
            search_dirs.append(Path(model_dir))
            yunet_path = Path(model_dir) / "face_detection_yunet_2023mar.onnx"
            if yunet_path.exists() and hasattr(cv2, "FaceDetectorYN"):
                self.yunet = cv2.FaceDetectorYN.create(
                    str(yunet_path), "", (320, 320), 0.65, 0.3, 5000
                )

        if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            search_dirs.append(Path(cv2.data.haarcascades))

        for directory in search_dirs:
            cascade_path = directory / "haarcascade_frontalface_default.xml"
            if cascade_path.exists():
                clf = cv2.CascadeClassifier(str(cascade_path))
                if not clf.empty():
                    self.haar = clf
                    break

    def detect_with_landmarks(
        self, frame_bgr: np.ndarray
    ) -> list[tuple[int, int, int, int, float, np.ndarray | None]]:
        """
        Return list of (x, y, w, h, confidence, raw_yunet_row_or_None)
        in original frame_bgr coordinates.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h_orig, w_orig = frame_bgr.shape[:2]
        scale = 1.0
        det_frame = frame_bgr
        if w_orig > self.max_det_width:
            scale = self.max_det_width / float(w_orig)
            det_frame = cv2.resize(
                frame_bgr,
                (self.max_det_width, max(1, int(h_orig * scale))),
                interpolation=cv2.INTER_LINEAR,
            )

        h_det, w_det = det_frame.shape[:2]
        inv_scale = 1.0 / scale

        if self.yunet is not None:
            self.yunet.setInputSize((w_det, h_det))
            _, faces = self.yunet.detect(det_frame)
            results: list[tuple[int, int, int, int, float, np.ndarray | None]] = []
            if faces is not None:
                for face in faces:
                    raw = face.copy()
                    if scale != 1.0:
                        raw[:14] = raw[:14] * inv_scale
                    x, y, w, h = int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3])
                    score = float(raw[-1])
                    x = max(0, x)
                    y = max(0, y)
                    w = min(w, w_orig - x)
                    h = min(h, h_orig - y)
                    if w >= self.min_face_size and h >= self.min_face_size:
                        results.append((x, y, w, h, score, raw))
            return results

        if self.haar is not None:
            gray = cv2.cvtColor(det_frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            rects = self.haar.detectMultiScale(
                gray,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=(max(24, int(self.min_face_size * scale)), max(24, int(self.min_face_size * scale))),
            )
            return [
                (int(x * inv_scale), int(y * inv_scale), int(w * inv_scale), int(h * inv_scale), 0.90, None)
                for (x, y, w, h) in rects
            ]

        gray = cv2.cvtColor(det_frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        edges = cv2.Canny(blurred, 35, 110)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[int, int, int, int, float, np.ndarray | None]] = []
        min_scaled = max(24, int(self.min_face_size * scale))
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w >= min_scaled and h >= min_scaled:
                aspect = w / float(h)
                if 0.55 <= aspect <= 1.65:
                    boxes.append(
                        (
                            int(x * inv_scale),
                            int(y * inv_scale),
                            int(w * inv_scale),
                            int(h * inv_scale),
                            0.70,
                            None,
                        )
                    )
        if boxes:
            return [max(boxes, key=lambda b: b[2] * b[3])]
        return []

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        """Return list of (x, y, w, h, confidence) bounding boxes."""
        return [(x, y, w, h, s) for (x, y, w, h, s, _) in self.detect_with_landmarks(frame_bgr)]
