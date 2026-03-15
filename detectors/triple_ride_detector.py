"""
Triple Riding Detection Module for Two-Wheelers.

Detects when more than 2 persons are riding on a single two-wheeler.
This is a traffic violation in India (Motor Vehicles Act).

Approach:
1. For each detected two-wheeler (motorcycle/scooter), find associated persons
2. Count the number of persons on/near each two-wheeler
3. If count > 2, flag as triple riding violation

Indian Context:
- Triple riding (3+ on a two-wheeler) is very common in India
- Fine under Motor Vehicles Act, 2019: Rs 1,000 + Rs 500 per extra passenger
- System should also detect quad-riding (4 persons) which is common in rural areas
"""

import cv2
import numpy as np
from loguru import logger
from dataclasses import dataclass
from typing import List, Tuple

from .vehicle_detector import Detection


@dataclass
class TripleRideViolation:
    """Represents a triple riding violation."""
    two_wheeler: Detection
    riders: List[Detection]
    rider_count: int


class TripleRideDetector:
    """
    Detects triple riding violations on two-wheelers.

    Associates persons with two-wheelers based on spatial proximity
    and overlap, then counts riders per vehicle.
    """

    def __init__(self, overlap_threshold: float = 0.15, proximity_ratio: float = 1.5):
        """
        Args:
            overlap_threshold: Minimum IoU/containment for person-vehicle association
            proximity_ratio: How far (as ratio of vehicle width) a person can be
                           from the vehicle center to be considered a rider
        """
        self.overlap_threshold = overlap_threshold
        self.proximity_ratio = proximity_ratio
        self.min_rider_count = 3  # 3 or more = violation

    def detect_violations(
        self,
        two_wheelers: List[Detection],
        persons: List[Detection],
    ) -> List[TripleRideViolation]:
        """
        Detect triple riding violations.

        Args:
            two_wheelers: Detected motorcycles/scooters
            persons: Detected persons in the frame

        Returns:
            List of TripleRideViolation objects
        """
        violations = []

        for tw in two_wheelers:
            riders = self._find_riders(tw, persons)

            if len(riders) >= self.min_rider_count:
                violation = TripleRideViolation(
                    two_wheeler=tw,
                    riders=riders,
                    rider_count=len(riders),
                )
                violations.append(violation)
                logger.warning(
                    f"TRIPLE RIDING: {len(riders)} persons on motorcycle "
                    f"#{tw.track_id} (confidence: {tw.confidence:.2f})"
                )

        return violations

    def _find_riders(
        self,
        two_wheeler: Detection,
        persons: List[Detection],
    ) -> List[Detection]:
        """
        Find all persons associated with a two-wheeler.

        Uses multiple criteria:
        1. Bounding box overlap
        2. Horizontal proximity
        3. Vertical positioning (person should be sitting level)
        """
        riders = []
        tw_x1, tw_y1, tw_x2, tw_y2 = two_wheeler.bbox
        tw_cx = (tw_x1 + tw_x2) // 2
        tw_cy = (tw_y1 + tw_y2) // 2
        tw_width = tw_x2 - tw_x1
        tw_height = tw_y2 - tw_y1

        for person in persons:
            p_x1, p_y1, p_x2, p_y2 = person.bbox
            p_cx = (p_x1 + p_x2) // 2
            p_cy = (p_y1 + p_y2) // 2
            p_height = p_y2 - p_y1

            # Criterion 1: Horizontal alignment
            # Person's center should be within proximity_ratio * vehicle width
            max_horizontal_dist = tw_width * self.proximity_ratio
            if abs(p_cx - tw_cx) > max_horizontal_dist:
                continue

            # Criterion 2: Vertical positioning
            # Person's lower body should overlap with the motorcycle
            # (they're sitting on it)
            vertical_overlap = min(p_y2, tw_y2) - max(p_y1, tw_y1)
            if vertical_overlap < min(p_height, tw_height) * 0.15:
                continue

            # Criterion 3: Person shouldn't be too far above the motorcycle
            if p_y2 < tw_y1 - p_height * 0.5:
                continue

            # Criterion 4: Person shouldn't be entirely below the motorcycle
            if p_y1 > tw_y2 + tw_height * 0.3:
                continue

            # Criterion 5: Direct overlap check
            if person.overlaps_with(two_wheeler, threshold=self.overlap_threshold):
                riders.append(person)
            elif abs(p_cx - tw_cx) < tw_width * 0.8:
                # Close horizontal proximity even without strong overlap
                # Common when riders are stacked front-to-back on a motorcycle
                riders.append(person)

        return riders

    def draw_annotations(
        self,
        frame: np.ndarray,
        violations: List[TripleRideViolation],
    ) -> np.ndarray:
        """Draw triple riding annotations on the frame."""
        annotated = frame.copy()

        for violation in violations:
            tw = violation.two_wheeler

            # Draw motorcycle bbox in orange
            cv2.rectangle(
                annotated,
                (tw.bbox[0], tw.bbox[1]),
                (tw.bbox[2], tw.bbox[3]),
                (0, 140, 255), 3
            )

            # Label with rider count
            label = f"TRIPLE RIDING: {violation.rider_count} persons"
            cv2.putText(
                annotated,
                label,
                (tw.bbox[0], tw.bbox[1] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
            )

            # Draw each rider
            for i, rider in enumerate(violation.riders):
                cv2.rectangle(
                    annotated,
                    (rider.bbox[0], rider.bbox[1]),
                    (rider.bbox[2], rider.bbox[3]),
                    (0, 0, 255), 2
                )
                cv2.putText(
                    annotated,
                    f"Rider {i+1}",
                    (rider.bbox[0], rider.bbox[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2
                )

        return annotated
