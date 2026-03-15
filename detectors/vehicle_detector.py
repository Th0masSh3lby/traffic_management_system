"""
Vehicle Detection Module using YOLOv8.

Detects vehicles (cars, motorcycles, buses, trucks) and persons in video frames.
Uses the COCO-pretrained YOLOv8 model.
"""

import numpy as np
from ultralytics import YOLO
from loguru import logger
from dataclasses import dataclass, field
from typing import List, Optional

from config import settings


@dataclass
class Detection:
    """Represents a single detected object."""
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple  # (x1, y1, x2, y2)
    track_id: Optional[int] = None

    @property
    def center(self) -> tuple:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> int:
        return self.width * self.height

    def overlaps_with(self, other: 'Detection', threshold: float = 0.3) -> bool:
        """Check if this detection overlaps with another by IoU or containment."""
        x1 = max(self.bbox[0], other.bbox[0])
        y1 = max(self.bbox[1], other.bbox[1])
        x2 = min(self.bbox[2], other.bbox[2])
        y2 = min(self.bbox[3], other.bbox[3])

        if x1 >= x2 or y1 >= y2:
            return False

        intersection = (x2 - x1) * (y2 - y1)
        min_area = min(self.area, other.area)

        # Use containment ratio instead of IoU for person-on-vehicle detection
        return (intersection / min_area) > threshold if min_area > 0 else False


@dataclass
class FrameDetections:
    """All detections in a single frame."""
    vehicles: List[Detection] = field(default_factory=list)
    two_wheelers: List[Detection] = field(default_factory=list)
    persons: List[Detection] = field(default_factory=list)
    all_detections: List[Detection] = field(default_factory=list)


class VehicleDetector:
    """
    YOLOv8-based vehicle and person detector.

    Uses COCO-pretrained model to detect:
    - Vehicles: car(2), motorcycle(3), bus(5), truck(7)
    - Persons: person(0)
    """

    # COCO class name mapping
    COCO_NAMES = {
        0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
        5: "bus", 7: "truck"
    }

    def __init__(self, model_path: str = None, device: str = None):
        self.model_path = model_path or settings.YOLO_MODEL
        self.device = device or settings.YOLO_DEVICE
        self.confidence = settings.CONFIDENCE_THRESHOLD
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load the YOLOv8 model."""
        try:
            self.model = YOLO(self.model_path)
            logger.info(f"Loaded YOLO model: {self.model_path} on device: {self.device}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise

    def detect(self, frame: np.ndarray, track: bool = True) -> FrameDetections:
        """
        Run detection on a single frame.

        Args:
            frame: BGR image as numpy array (from OpenCV)
            track: Whether to use object tracking (for consistent IDs across frames)

        Returns:
            FrameDetections with categorized detections
        """
        result = FrameDetections()

        try:
            if track:
                results = self.model.track(
                    frame,
                    conf=self.confidence,
                    device=self.device,
                    persist=True,
                    verbose=False,
                    classes=[0, 2, 3, 5, 7],  # person, car, motorcycle, bus, truck
                )
            else:
                results = self.model(
                    frame,
                    conf=self.confidence,
                    device=self.device,
                    verbose=False,
                    classes=[0, 2, 3, 5, 7],
                )

            if not results or len(results) == 0:
                return result

            boxes = results[0].boxes
            if boxes is None or len(boxes) == 0:
                return result

            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                track_id = int(box.id[0]) if box.id is not None else None

                detection = Detection(
                    class_id=cls_id,
                    class_name=self.COCO_NAMES.get(cls_id, "unknown"),
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    track_id=track_id,
                )

                result.all_detections.append(detection)

                if cls_id == settings.PERSON_CLASS:
                    result.persons.append(detection)
                elif cls_id in settings.TWO_WHEELER_CLASSES:
                    result.two_wheelers.append(detection)
                    result.vehicles.append(detection)
                elif cls_id in settings.VEHICLE_CLASSES:
                    result.vehicles.append(detection)

        except Exception as e:
            logger.error(f"Detection error: {e}")

        return result

    def reset_tracker(self):
        """Reset the object tracker (call when switching videos)."""
        if self.model:
            self.model.predictor = None
            logger.debug("Object tracker reset")
