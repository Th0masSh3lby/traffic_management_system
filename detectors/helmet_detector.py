"""
Helmet Detection Module for Two-Wheeler Riders.

Detects whether riders on motorcycles/scooters are wearing helmets.

Approach:
1. For each detected two-wheeler, find persons overlapping with it
2. Extract the head region of each rider (upper 30% of person bbox)
3. Analyze the head region for helmet presence using:
   - Color analysis (helmets are typically dark/colored objects)
   - Shape analysis (helmets create a rounded profile)
   - Aspect ratio of head region
4. For production: can be swapped with a dedicated helmet YOLO model

Indian Context:
- Many riders in India ride without helmets, especially pillion riders
- System needs to detect both rider and pillion helmet status
- Sikh turban exemption awareness (configurable)
"""

import cv2
import numpy as np
from loguru import logger
from dataclasses import dataclass
from typing import List, Tuple, Optional

from config import settings
from .vehicle_detector import Detection


@dataclass
class RiderInfo:
    """Information about a rider on a two-wheeler."""
    person_detection: Detection
    has_helmet: bool
    helmet_confidence: float
    head_region: Optional[Tuple[int, int, int, int]] = None  # x1, y1, x2, y2


@dataclass
class HelmetViolation:
    """Represents a no-helmet violation."""
    two_wheeler: Detection
    riders: List[RiderInfo]
    riders_without_helmet: int
    total_riders: int


class HelmetDetector:
    """
    Detects helmet violations on two-wheelers.

    Uses a combination of person-vehicle association and head region analysis
    to determine if riders are wearing helmets.
    """

    def __init__(self, confidence_threshold: float = None):
        self.confidence_threshold = confidence_threshold or settings.HELMET_CONFIDENCE

        # Head region is the upper portion of the person bounding box
        self.head_ratio = 0.30  # Top 30% of person bbox is considered head region

        # HSV ranges for common helmet colors
        # Helmets are typically dark/saturated colored objects
        self.min_dark_ratio = 0.25  # Minimum ratio of dark pixels for helmet
        self.min_saturation = 40

    def detect_violations(
        self,
        frame: np.ndarray,
        two_wheelers: List[Detection],
        persons: List[Detection],
    ) -> List[HelmetViolation]:
        """
        Check for helmet violations on detected two-wheelers.

        Args:
            frame: Current video frame (BGR)
            two_wheelers: Detected motorcycles/scooters
            persons: Detected persons in the frame

        Returns:
            List of HelmetViolation objects
        """
        violations = []

        for tw in two_wheelers:
            # Find riders associated with this two-wheeler
            riders = self._find_riders(tw, persons)

            if not riders:
                continue

            # Check helmet status for each rider
            rider_infos = []
            riders_without_helmet = 0

            for person in riders:
                has_helmet, confidence, head_bbox = self._check_helmet(frame, person)
                rider_info = RiderInfo(
                    person_detection=person,
                    has_helmet=has_helmet,
                    helmet_confidence=confidence,
                    head_region=head_bbox,
                )
                rider_infos.append(rider_info)

                if not has_helmet:
                    riders_without_helmet += 1

            # If any rider doesn't have a helmet, it's a violation
            if riders_without_helmet > 0:
                violation = HelmetViolation(
                    two_wheeler=tw,
                    riders=rider_infos,
                    riders_without_helmet=riders_without_helmet,
                    total_riders=len(riders),
                )
                violations.append(violation)
                logger.warning(
                    f"NO HELMET: {riders_without_helmet}/{len(riders)} riders "
                    f"without helmet on motorcycle #{tw.track_id}"
                )

        return violations

    def _find_riders(
        self,
        two_wheeler: Detection,
        persons: List[Detection],
    ) -> List[Detection]:
        """
        Find persons who are riding a specific two-wheeler.

        Uses spatial overlap and relative positioning to associate
        persons with two-wheelers.
        """
        riders = []
        tw_x1, tw_y1, tw_x2, tw_y2 = two_wheeler.bbox
        tw_cx = (tw_x1 + tw_x2) // 2
        tw_width = tw_x2 - tw_x1

        for person in persons:
            p_x1, p_y1, p_x2, p_y2 = person.bbox
            p_cx = (p_x1 + p_x2) // 2

            # Check 1: Person's bottom should be near/within the two-wheeler bbox
            # Riders sit on the motorcycle, so their lower body overlaps
            vertical_overlap = min(p_y2, tw_y2) - max(p_y1, tw_y1)
            person_height = p_y2 - p_y1

            if vertical_overlap < person_height * 0.2:
                continue

            # Check 2: Person should be horizontally aligned with the two-wheeler
            horizontal_distance = abs(p_cx - tw_cx)
            if horizontal_distance > tw_width * 1.2:
                continue

            # Check 3: Person's bottom should be near the motorcycle
            # (not floating above or below)
            if p_y2 < tw_y1 - person_height * 0.3:
                continue

            # Check 4: Use overlap detection
            if person.overlaps_with(two_wheeler, threshold=0.15):
                riders.append(person)
            elif horizontal_distance < tw_width * 0.8 and vertical_overlap > person_height * 0.3:
                riders.append(person)

        return riders

    def _check_helmet(
        self,
        frame: np.ndarray,
        person: Detection,
    ) -> Tuple[bool, float, Optional[Tuple[int, int, int, int]]]:
        """
        Check if a person is wearing a helmet by analyzing their head region.

        Returns:
            Tuple of (has_helmet: bool, confidence: float, head_bbox: tuple)
        """
        p_x1, p_y1, p_x2, p_y2 = person.bbox
        person_height = p_y2 - p_y1
        person_width = p_x2 - p_x1

        # Extract head region (upper portion of person bbox)
        head_height = int(person_height * self.head_ratio)
        head_x1 = max(0, p_x1 - int(person_width * 0.1))
        head_y1 = max(0, p_y1)
        head_x2 = min(frame.shape[1], p_x2 + int(person_width * 0.1))
        head_y2 = p_y1 + head_height

        head_bbox = (head_x1, head_y1, head_x2, head_y2)

        # Extract head region from frame
        head_region = frame[head_y1:head_y2, head_x1:head_x2]
        if head_region.size == 0 or head_region.shape[0] < 5 or head_region.shape[1] < 5:
            return False, 0.0, head_bbox

        # Convert to HSV for color analysis
        hsv = cv2.cvtColor(head_region, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(head_region, cv2.COLOR_BGR2GRAY)

        # Feature 1: Dark pixel ratio (helmets tend to be darker than hair/skin)
        dark_mask = gray < 80
        dark_ratio = np.sum(dark_mask) / dark_mask.size

        # Feature 2: Color saturation (helmets often have saturated colors)
        saturation = hsv[:, :, 1]
        high_sat_ratio = np.sum(saturation > self.min_saturation) / saturation.size

        # Feature 3: Edge density (helmets have smoother, more uniform surfaces)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        # Feature 4: Roundness analysis using contours
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        roundness_score = 0.0
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            perimeter = cv2.arcLength(largest, True)
            if perimeter > 0:
                roundness_score = 4 * np.pi * area / (perimeter * perimeter)

        # Feature 5: Color uniformity (helmets are more uniform in color)
        color_std = np.std(hsv[:, :, 0])  # Hue standard deviation
        color_uniformity = 1.0 / (1.0 + color_std / 30.0)

        # Combine features into a helmet score
        # Higher score = more likely to have a helmet
        helmet_score = (
            dark_ratio * 0.20 +
            high_sat_ratio * 0.20 +
            (1 - edge_density) * 0.15 +  # Less edges = smoother surface
            roundness_score * 0.25 +
            color_uniformity * 0.20
        )

        # Normalize to 0-1 range
        helmet_score = min(1.0, max(0.0, helmet_score))

        has_helmet = helmet_score > self.confidence_threshold

        return has_helmet, helmet_score, head_bbox

    def draw_annotations(
        self,
        frame: np.ndarray,
        violations: List[HelmetViolation],
    ) -> np.ndarray:
        """Draw helmet violation annotations on the frame."""
        annotated = frame.copy()

        for violation in violations:
            # Draw two-wheeler bbox
            tw = violation.two_wheeler
            cv2.rectangle(
                annotated,
                (tw.bbox[0], tw.bbox[1]),
                (tw.bbox[2], tw.bbox[3]),
                (0, 165, 255), 2
            )

            for rider in violation.riders:
                color = (0, 255, 0) if rider.has_helmet else (0, 0, 255)
                label = "HELMET" if rider.has_helmet else "NO HELMET"

                # Draw person bbox
                p = rider.person_detection
                cv2.rectangle(
                    annotated,
                    (p.bbox[0], p.bbox[1]),
                    (p.bbox[2], p.bbox[3]),
                    color, 2
                )

                # Draw head region
                if rider.head_region:
                    hx1, hy1, hx2, hy2 = rider.head_region
                    cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), color, 2)
                    cv2.putText(
                        annotated,
                        f"{label} ({rider.helmet_confidence:.2f})",
                        (hx1, hy1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                    )

        return annotated
