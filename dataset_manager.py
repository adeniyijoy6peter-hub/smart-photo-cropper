import json
from pathlib import Path
from datetime import datetime, timezone
import uuid


class CorrectionDataset:
    """
    Stores human-reviewed corner coordinates and source metadata.
    This is a record format for future training, not an automatic trainer.
    """

    def __init__(self, dataset_dir):
        self.root = Path(dataset_dir)
        self.records = self.root / "corrections"
        self.records.mkdir(parents=True, exist_ok=True)

    def record(self, item, cropped=None):
        if item.image is None or item.corners is None:
            return None
        record_id = uuid.uuid4().hex
        width, height = item.image.size
        payload = {
            "record_id": record_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_filename": item.path.name,
            "source_path": str(item.path),
            "image_width": width,
            "image_height": height,
            "ai_confidence": item.confidence,
            "review_status": item.status,
            "corners_pixels": [[float(x), float(y)] for x, y in item.corners],
            "corners_normalized": [
                [float(x) / max(1, width - 1), float(y) / max(1, height - 1)]
                for x, y in item.corners
            ],
            "coordinate_order": ["top_left", "top_right", "bottom_right", "bottom_left"]
        }
        path = self.records / f"{record_id}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path
