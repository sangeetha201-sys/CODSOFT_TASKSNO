from pathlib import Path
import cv2
import numpy as np


class FaceRecognizer:
    """
    Fast pluggable face embedding extractor & vectorized cosine-similarity matcher.
    Priority in 'auto' mode:
      1. facenet (facenet-pytorch InceptionResnetV1)
      2. arcface (insightface FaceAnalysis)
      3. sface (OpenCV FaceRecognizerSF ONNX - fast 128-D deep model)
      4. opencv_descriptor (zero-dependency HOG + spatial patch fallback)
    """

    DEFAULT_THRESHOLDS = {
        "facenet": 0.55,
        "arcface": 0.45,
        "sface": 0.32,
        "opencv_descriptor": 0.58,
    }

    def __init__(self, backend: str = "auto", model_dir: str | None = None):
        self.model_dir = model_dir
        self.requested_backend = backend
        self.backend_name = "opencv_descriptor"
        self._facenet = None
        self._arcface = None
        self._sface = None
        self._hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
        self._init_backend(backend)

    def recommended_threshold(self, configured: float | None = None) -> float:
        if self.backend_name == "sface":
            # Guard against legacy 0.58 defaults that are too high for SFace cosine space
            if configured is None or configured > 0.50:
                return self.DEFAULT_THRESHOLDS["sface"]
            return configured
        if configured is not None:
            return configured
        return self.DEFAULT_THRESHOLDS.get(self.backend_name, 0.55)

    def _init_backend(self, backend: str) -> None:
        order = (
            ["facenet", "arcface", "sface", "opencv_descriptor"]
            if backend == "auto"
            else [backend, "opencv_descriptor"]
        )
        for candidate in order:
            if candidate == "facenet" and self._try_init_facenet():
                self.backend_name = "facenet"
                return
            if candidate == "arcface" and self._try_init_arcface():
                self.backend_name = "arcface"
                return
            if candidate == "sface" and self._try_init_sface():
                self.backend_name = "sface"
                return
            if candidate in ("opencv_descriptor", "opencv_lbph"):
                self.backend_name = "opencv_descriptor"
                return

    def _try_init_facenet(self) -> bool:
        try:
            from facenet_pytorch import InceptionResnetV1  # type: ignore

            self._facenet = InceptionResnetV1(pretrained="vggface2").eval()
            return True
        except Exception:
            return False

    def _try_init_arcface(self) -> bool:
        try:
            from insightface.app import FaceAnalysis  # type: ignore

            app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=-1, det_size=(320, 320))
            self._arcface = app
            return True
        except Exception:
            return False

    def _try_init_sface(self) -> bool:
        if not self.model_dir or not hasattr(cv2, "FaceRecognizerSF"):
            return False
        sface_path = Path(self.model_dir) / "face_recognition_sface_2021dec.onnx"
        if not sface_path.exists():
            return False
        try:
            self._sface = cv2.FaceRecognizerSF.create(str(sface_path), "")
            return True
        except Exception:
            return False

    def extract_embedding(
        self,
        face_bgr: np.ndarray,
        full_frame: np.ndarray | None = None,
        raw_face: np.ndarray | None = None,
    ) -> tuple[str, np.ndarray]:
        """Extract an L2-normalized embedding vector from a face image."""
        if face_bgr is None or face_bgr.size == 0:
            raise ValueError("Empty face image supplied")

        if self.backend_name == "facenet" and self._facenet is not None:
            import torch  # type: ignore

            rgb = cv2.cvtColor(cv2.resize(face_bgr, (160, 160)), cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0)
            tensor = (tensor - 127.5) / 128.0
            with torch.no_grad():
                emb = self._facenet(tensor).squeeze(0).cpu().numpy()
            return "facenet", self._l2_normalize(emb)

        if self.backend_name == "arcface" and self._arcface is not None:
            faces = self._arcface.get(face_bgr)
            if faces:
                return "arcface", self._l2_normalize(faces[0].embedding)

        if self.backend_name == "sface" and self._sface is not None:
            if full_frame is not None and raw_face is not None:
                aligned = self._sface.alignCrop(full_frame, raw_face)
            else:
                aligned = cv2.resize(face_bgr, (112, 112))
            feat = self._sface.feature(aligned).flatten()
            return "sface", self._l2_normalize(feat)

        gray = cv2.cvtColor(cv2.resize(face_bgr, (64, 64)), cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        hog_vec = self._hog.compute(gray_eq).flatten().astype(np.float32)
        patch = cv2.resize(gray_eq, (16, 16)).flatten().astype(np.float32) / 255.0
        patch = patch - np.mean(patch)
        combined = np.concatenate([self._l2_normalize(hog_vec), self._l2_normalize(patch)])
        return "opencv_descriptor", self._l2_normalize(combined)

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            return vec.astype(np.float32)
        return (vec / norm).astype(np.float32)

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        if a.shape != b.shape:
            return 0.0
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-12:
            return 0.0
        return float(np.dot(a, b) / denom)

    def match_matrix(
        self,
        query_vec: np.ndarray,
        student_ids: list[int],
        emb_matrix: np.ndarray | None,
        threshold: float = 0.363,
    ) -> tuple[int | None, float]:
        """Vectorized cosine match against L2-normalized embedding matrix (N, D)."""
        if emb_matrix is None or len(student_ids) == 0 or emb_matrix.shape[1] != query_vec.shape[0]:
            return None, 0.0

        scores = emb_matrix @ query_vec
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        if best_score >= threshold:
            return student_ids[best_idx], best_score
        return None, max(0.0, best_score)

    def match(
        self,
        query_vec: np.ndarray,
        known_items: list[tuple[int, np.ndarray]],
        threshold: float = 0.363,
    ) -> tuple[int | None, float]:
        if not known_items:
            return None, 0.0
        ids = [item[0] for item in known_items]
        valid_vecs = [item[1] for item in known_items if item[1].shape == query_vec.shape]
        if len(valid_vecs) != len(known_items):
            best_id = None
            best_score = -1.0
            for sid, ref in known_items:
                score = self.cosine_similarity(query_vec, ref)
                if score > best_score:
                    best_score = score
                    best_id = sid
            return (best_id, best_score) if (best_id is not None and best_score >= threshold) else (None, max(0.0, best_score))
        matrix = np.vstack(valid_vecs).astype(np.float32)
        return self.match_matrix(query_vec, ids, matrix, threshold=threshold)
