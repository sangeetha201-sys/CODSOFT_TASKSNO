from pathlib import Path
import urllib.request

MODEL_URLS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}


def ensure_models(model_dir: str) -> None:
    """Download free OpenCV Zoo ONNX models if not already cached locally."""
    cache = Path(model_dir)
    cache.mkdir(parents=True, exist_ok=True)
    for filename, url in MODEL_URLS.items():
        target = cache / filename
        if not target.exists():
            try:
                urllib.request.urlretrieve(url, target)
            except Exception:
                # Fall back gracefully to Haar/contour/OpenCV descriptor if offline
                pass
