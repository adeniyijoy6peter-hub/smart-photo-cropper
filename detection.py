from pathlib import Path
import numpy as np


class PhotoDetector:
    """Wrapper around the existing Ultralytics OBB ONNX model."""

    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.model = None

    def load(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        from ultralytics import YOLO
        self.model = YOLO(str(self.model_path))

    @staticmethod
    def order_corners(points):
        points = np.asarray(points, dtype=np.float32)
        center = points.mean(axis=0)
        angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
        ordered = points[np.argsort(angles)]
        start = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
        return np.roll(ordered, -start, axis=0).astype(np.float32)

    def detect(self, image):
        if self.model is None:
            return None, None
        results = self.model.predict(source=np.asarray(image.convert("RGB")), conf=0.25, verbose=False)
        if not results or results[0].obb is None or len(results[0].obb) == 0:
            return None, None
        obb = results[0].obb
        confidences = obb.conf.cpu().numpy()
        best = int(np.argmax(confidences))
        points = obb.xyxyxyxy.cpu().numpy()[best]
        return self.order_corners(points), float(confidences[best])
