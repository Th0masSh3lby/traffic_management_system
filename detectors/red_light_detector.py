"""
Red Light Violation Detection Module.

Detects vehicles that cross the stop line while the traffic light is red.
Uses color analysis in HSV space to determine traffic light state.

How it works:
1. User configures a Region of Interest (ROI) for the traffic light
2. User configures the stop line position (Y coordinate)
3. System monitors traffic light color using HSV thresholds
4. Tracks vehicles crossing the stop line during red light
5. Records violation with captured frame and vehicle crop
"""

import cv2
import numpy as np
from loguru import logger
from dataclasses import dataclass
from typing import Optional, Dict, Set, Tuple
from enum import Enum

from .vehicle_detector import Detection


class TrafficLightState(str, Enum):
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    UNKNOWN = "unknown"


@dataclass
class RedLightConfig:
    """Configuration for red light violation detection at a specific camera."""
    # Traffic light region of interest (x1, y1, x2, y2)
    traffic_light_roi: Tuple[int, int, int, int] = (0, 0, 100, 200)

    # Stop line Y coordinate (vehicles below this during red = violation)
    stop_line_y: int = 400

    # Direction of traffic flow: "down" means vehicles move top-to-bottom
    traffic_direction: str = "down"  # "down" or "up"

    # Minimum frames a vehicle must be tracked crossing the line
    min_crossing_frames: int = 2

    # HSV thresholds for color detection
    # Red color in HSV has two ranges (wraps around 0/180)
    red_lower1: Tuple[int, int, int] = (0, 100, 100)
    red_upper1: Tuple[int, int, int] = (10, 255, 255)
    red_lower2: Tuple[int, int, int] = (160, 100, 100)
    red_upper2: Tuple[int, int, int] = (180, 255, 255)

    green_lower: Tuple[int, int, int] = (35, 100, 100)
    green_upper: Tuple[int, int, int] = (85, 255, 255)

    yellow_lower: Tuple[int, int, int] = (15, 100, 100)
    yellow_upper: Tuple[int, int, int] = (35, 255, 255)


class RedLightViolationDetector:
    """
    Detects red light violations by monitoring traffic light state
    and vehicle positions relative to the stop line.
    """

    def __init__(self, config: RedLightConfig = None):
        self.config = config or RedLightConfig()
        self.current_light_state = TrafficLightState.UNKNOWN

        # Track vehicles that were above the stop line during red
        # Maps track_id -> {"first_seen_above": bool, "crossed": bool}
        self._tracked_vehicles: Dict[int, dict] = {}

        # Set of track IDs already flagged as violations (to avoid duplicates)
        self._violation_ids: Set[int] = set()

        # Smoothing: require consistent red detection across multiple frames
        self._light_state_history = []
        self._history_size = 5

    def detect_traffic_light_state(self, frame: np.ndarray) -> TrafficLightState:
        """
        Determine the current traffic light state using HSV color analysis.

        Args:
            frame: Full BGR frame from the video

        Returns:
            Current traffic light state (RED, YELLOW, GREEN, or UNKNOWN)
        """
        roi = self.config.traffic_light_roi
        x1, y1, x2, y2 = roi

        # Extract traffic light region
        light_region = frame[y1:y2, x1:x2]
        if light_region.size == 0:
            return TrafficLightState.UNKNOWN

        # Convert to HSV
        hsv = cv2.cvtColor(light_region, cv2.COLOR_BGR2HSV)

        # Create masks for each color
        red_mask1 = cv2.inRange(hsv,
                                np.array(self.config.red_lower1),
                                np.array(self.config.red_upper1))
        red_mask2 = cv2.inRange(hsv,
                                np.array(self.config.red_lower2),
                                np.array(self.config.red_upper2))
        red_mask = red_mask1 | red_mask2

        green_mask = cv2.inRange(hsv,
                                 np.array(self.config.green_lower),
                                 np.array(self.config.green_upper))

        yellow_mask = cv2.inRange(hsv,
                                  np.array(self.config.yellow_lower),
                                  np.array(self.config.yellow_upper))

        # Count pixels for each color
        red_pixels = cv2.countNonZero(red_mask)
        green_pixels = cv2.countNonZero(green_mask)
        yellow_pixels = cv2.countNonZero(yellow_mask)

        total_pixels = light_region.shape[0] * light_region.shape[1]
        min_pixel_ratio = 0.02  # At least 2% of ROI should be the detected color

        # Determine state based on dominant color
        counts = {
            TrafficLightState.RED: red_pixels,
            TrafficLightState.GREEN: green_pixels,
            TrafficLightState.YELLOW: yellow_pixels,
        }

        dominant = max(counts, key=counts.get)
        if counts[dominant] / total_pixels < min_pixel_ratio:
            state = TrafficLightState.UNKNOWN
        else:
            state = dominant

        # Smooth the detection using history
        self._light_state_history.append(state)
        if len(self._light_state_history) > self._history_size:
            self._light_state_history.pop(0)

        # Use majority voting
        from collections import Counter
        counter = Counter(self._light_state_history)
        self.current_light_state = counter.most_common(1)[0][0]

        return self.current_light_state

    def check_violations(
        self,
        frame: np.ndarray,
        vehicles: list,
    ) -> list:
        """
        Check if any vehicles have crossed the stop line during a red light.

        Args:
            frame: Current video frame
            vehicles: List of Detection objects for vehicles

        Returns:
            List of Detection objects that are violations
        """
        violations = []

        # Only check violations when light is RED
        if self.current_light_state != TrafficLightState.RED:
            # When light is not red, update tracking to know vehicles are "legal"
            for v in vehicles:
                if v.track_id is not None:
                    self._tracked_vehicles[v.track_id] = {
                        "above_line": self._is_above_stop_line(v),
                        "crossed": False,
                    }
            return violations

        # Light is RED - check each vehicle
        for vehicle in vehicles:
            if vehicle.track_id is None:
                continue

            track_id = vehicle.track_id
            is_above = self._is_above_stop_line(vehicle)
            center_y = vehicle.center[1]

            # Get previous tracking state
            prev_state = self._tracked_vehicles.get(track_id)

            if prev_state is None:
                # New vehicle - record its position
                self._tracked_vehicles[track_id] = {
                    "above_line": is_above,
                    "crossed": False,
                }
                continue

            # Check if vehicle has crossed the stop line
            was_above = prev_state.get("above_line", True)
            has_crossed = prev_state.get("crossed", False)

            if was_above and not is_above and not has_crossed:
                # Vehicle just crossed the stop line during red!
                if track_id not in self._violation_ids:
                    self._violation_ids.add(track_id)
                    violations.append(vehicle)
                    logger.warning(
                        f"RED LIGHT VIOLATION: Vehicle #{track_id} "
                        f"({vehicle.class_name}) crossed stop line at y={center_y}"
                    )

                self._tracked_vehicles[track_id]["crossed"] = True

            # Update position
            self._tracked_vehicles[track_id]["above_line"] = is_above

        return violations

    def _is_above_stop_line(self, vehicle: Detection) -> bool:
        """Check if a vehicle's bottom edge is above the stop line."""
        _, _, _, y2 = vehicle.bbox
        if self.config.traffic_direction == "down":
            return y2 < self.config.stop_line_y
        else:
            return y2 > self.config.stop_line_y

    def draw_annotations(self, frame: np.ndarray) -> np.ndarray:
        """Draw traffic light ROI and stop line on the frame for visualization."""
        annotated = frame.copy()

        # Draw traffic light ROI
        roi = self.config.traffic_light_roi
        color_map = {
            TrafficLightState.RED: (0, 0, 255),
            TrafficLightState.GREEN: (0, 255, 0),
            TrafficLightState.YELLOW: (0, 255, 255),
            TrafficLightState.UNKNOWN: (128, 128, 128),
        }
        color = color_map.get(self.current_light_state, (128, 128, 128))
        cv2.rectangle(annotated, (roi[0], roi[1]), (roi[2], roi[3]), color, 2)
        cv2.putText(
            annotated,
            f"Light: {self.current_light_state.value}",
            (roi[0], roi[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )

        # Draw stop line
        h, w = frame.shape[:2]
        stop_y = self.config.stop_line_y
        line_color = (0, 0, 255) if self.current_light_state == TrafficLightState.RED else (0, 255, 0)
        cv2.line(annotated, (0, stop_y), (w, stop_y), line_color, 3)
        cv2.putText(
            annotated,
            "STOP LINE",
            (10, stop_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, line_color, 2
        )

        return annotated

    def reset(self):
        """Reset tracking state (call between videos)."""
        self._tracked_vehicles.clear()
        self._violation_ids.clear()
        self._light_state_history.clear()
        self.current_light_state = TrafficLightState.UNKNOWN
