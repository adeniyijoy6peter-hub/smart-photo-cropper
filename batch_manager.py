from dataclasses import dataclass
from pathlib import Path
from PIL import Image


@dataclass
class BatchItem:
    path: Path
    image: Image.Image = None
    corners: object = None
    confidence: float = None
    status: str = "Needs Manual Correction"
    error: str = None
    output_path: str = None


def process_batch(paths, read_image, detector=None):
    """Reusable processing function. It never saves output images."""
    items = []
    for path in paths:
        item = BatchItem(path=Path(path))
        try:
            item.image = read_image(path)
            if detector is not None:
                corners, confidence = detector.detect(item.image)
                item.corners = corners
                item.confidence = confidence
                item.status = "AI Detected" if corners is not None else "Needs Manual Correction"
        except Exception as exc:
            item.status = "Load Error"
            item.error = str(exc)
        items.append(item)
    return items
