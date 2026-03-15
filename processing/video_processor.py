"""
Video Processing Pipeline.

Orchestrates all detection modules to process video frames and detect violations.

Pipeline for each frame:
1. Read frame from video source
2. Run vehicle detection (YOLO)
3. Check for red light violations
4. Check for helmet violations on two-wheelers
5. Check for triple riding on two-wheelers
6. Run plate recognition on violating vehicles
7. Save violation evidence (images)
8. Store results in database
"""

import os
import cv2
import time
import asyncio
import numpy as np
from datetime import datetime
from loguru import logger
from typing import Optional, Callable, Dict, Any
from dataclasses import dataclass, field

from config import settings, ensure_directories
from detectors.vehicle_detector import VehicleDetector, FrameDetections
from detectors.red_light_detector import RedLightViolationDetector, RedLightConfig
from detectors.helmet_detector import HelmetDetector
from detectors.triple_ride_detector import TripleRideDetector
from detectors.plate_recognizer import PlateRecognizer


@dataclass
class ProcessingStats:
    """Statistics for a video processing run."""
    total_frames: int = 0
    processed_frames: int = 0
    red_light_violations: int = 0
    helmet_violations: int = 0
    triple_ride_violations: int = 0
    plates_recognized: int = 0
    processing_fps: float = 0.0
    start_time: float = 0.0
    elapsed_time: float = 0.0

    def to_dict(self) -> dict:
        return {
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "red_light_violations": self.red_light_violations,
            "helmet_violations": self.helmet_violations,
            "triple_ride_violations": self.triple_ride_violations,
            "plates_recognized": self.plates_recognized,
            "processing_fps": round(self.processing_fps, 2),
            "elapsed_time": round(self.elapsed_time, 2),
        }


@dataclass
class ViolationRecord:
    """A violation detected during processing."""
    violation_type: str
    frame_number: int
    timestamp: datetime
    confidence: float
    vehicle_bbox: tuple
    vehicle_type: str
    plate_number: Optional[str] = None
    plate_confidence: Optional[float] = None
    full_frame_path: Optional[str] = None
    vehicle_crop_path: Optional[str] = None
    plate_crop_path: Optional[str] = None
    details: Optional[dict] = None


class VideoProcessor:
    """
    Main video processing pipeline that orchestrates all detection modules.
    """

    def __init__(
        self,
        red_light_config: RedLightConfig = None,
        enable_red_light: bool = True,
        enable_helmet: bool = True,
        enable_triple_ride: bool = True,
        enable_plate_recognition: bool = True,
    ):
        ensure_directories()

        # Initialize detectors
        self.vehicle_detector = VehicleDetector()
        self.plate_recognizer = PlateRecognizer()

        self.enable_red_light = enable_red_light
        self.enable_helmet = enable_helmet
        self.enable_triple_ride = enable_triple_ride
        self.enable_plate_recognition = enable_plate_recognition

        if enable_red_light:
            self.red_light_detector = RedLightViolationDetector(red_light_config)
        if enable_helmet:
            self.helmet_detector = HelmetDetector()
        if enable_triple_ride:
            self.triple_ride_detector = TripleRideDetector()

        # Processing state
        self.stats = ProcessingStats()
        self.violations: list = []
        self._is_processing = False
        self._cancel_requested = False

        # Callback for real-time updates
        self._progress_callback: Optional[Callable] = None
        self._violation_callback: Optional[Callable] = None

    def set_callbacks(
        self,
        progress_callback: Callable = None,
        violation_callback: Callable = None,
    ):
        """Set callbacks for progress updates and violation notifications."""
        self._progress_callback = progress_callback
        self._violation_callback = violation_callback

    def process_video(
        self,
        video_path: str,
        output_video_path: str = None,
        camera_id: int = None,
    ) -> ProcessingStats:
        """
        Process an entire video file for violations.

        Args:
            video_path: Path to the input video file
            output_video_path: Optional path for annotated output video
            camera_id: Camera ID for database association

        Returns:
            ProcessingStats with results summary
        """
        logger.info(f"Starting video processing: {video_path}")
        self._is_processing = True
        self._cancel_requested = False
        self.stats = ProcessingStats()
        self.violations = []

        # Reset tracker for new video
        self.vehicle_detector.reset_tracker()
        if self.enable_red_light:
            self.red_light_detector.reset()

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            self._is_processing = False
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        # Video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.stats.total_frames = total_frames
        self.stats.start_time = time.time()

        logger.info(f"Video: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")

        # Optional: output annotated video
        out_writer = None
        if output_video_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(
                output_video_path, fourcc,
                fps / settings.FRAME_SKIP,
                (width, height)
            )

        frame_count = 0

        try:
            while cap.isOpened() and not self._cancel_requested:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Skip frames for performance
                if frame_count % settings.FRAME_SKIP != 0:
                    continue

                self.stats.processed_frames += 1

                # Process the frame
                annotated_frame = self._process_frame(
                    frame, frame_count, video_path, camera_id
                )

                # Write annotated frame
                if out_writer and annotated_frame is not None:
                    out_writer.write(annotated_frame)

                # Update progress
                elapsed = time.time() - self.stats.start_time
                self.stats.elapsed_time = elapsed
                if elapsed > 0:
                    self.stats.processing_fps = self.stats.processed_frames / elapsed

                if self._progress_callback:
                    progress = frame_count / total_frames if total_frames > 0 else 0
                    self._progress_callback({
                        "progress": progress,
                        "frame": frame_count,
                        "total_frames": total_frames,
                        "stats": self.stats.to_dict(),
                    })

        except Exception as e:
            logger.error(f"Error processing video: {e}")
            raise
        finally:
            cap.release()
            if out_writer:
                out_writer.release()
            self._is_processing = False

        logger.info(
            f"Processing complete: {self.stats.processed_frames} frames, "
            f"{len(self.violations)} violations found in {self.stats.elapsed_time:.1f}s"
        )

        return self.stats

    def _process_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        video_source: str,
        camera_id: int = None,
    ) -> np.ndarray:
        """
        Process a single frame through all detection modules.

        Returns annotated frame.
        """
        annotated = frame.copy()

        # Step 1: Detect vehicles and persons
        detections: FrameDetections = self.vehicle_detector.detect(frame)

        # Draw all detections
        for det in detections.all_detections:
            color = (0, 255, 0)  # Green for normal
            cv2.rectangle(
                annotated,
                (det.bbox[0], det.bbox[1]),
                (det.bbox[2], det.bbox[3]),
                color, 1
            )
            label = f"{det.class_name}"
            if det.track_id is not None:
                label += f" #{det.track_id}"
            cv2.putText(
                annotated, label,
                (det.bbox[0], det.bbox[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1
            )

        # Step 2: Red light violations
        if self.enable_red_light:
            light_state = self.red_light_detector.detect_traffic_light_state(frame)
            red_violations = self.red_light_detector.check_violations(
                frame, detections.vehicles
            )
            annotated = self.red_light_detector.draw_annotations(annotated)

            for v in red_violations:
                self._record_violation(
                    "red_light", frame, frame_number, v,
                    video_source, camera_id
                )

        # Step 3: Helmet violations (only for two-wheelers)
        if self.enable_helmet and detections.two_wheelers:
            helmet_violations = self.helmet_detector.detect_violations(
                frame, detections.two_wheelers, detections.persons
            )
            annotated = self.helmet_detector.draw_annotations(annotated, helmet_violations)

            for hv in helmet_violations:
                self._record_violation(
                    "no_helmet", frame, frame_number, hv.two_wheeler,
                    video_source, camera_id,
                    details={
                        "total_riders": hv.total_riders,
                        "riders_without_helmet": hv.riders_without_helmet,
                        "rider_details": [
                            {"has_helmet": r.has_helmet, "confidence": r.helmet_confidence}
                            for r in hv.riders
                        ],
                    }
                )

        # Step 4: Triple riding (only for two-wheelers)
        if self.enable_triple_ride and detections.two_wheelers:
            triple_violations = self.triple_ride_detector.detect_violations(
                detections.two_wheelers, detections.persons
            )
            annotated = self.triple_ride_detector.draw_annotations(
                annotated, triple_violations
            )

            for tv in triple_violations:
                self._record_violation(
                    "triple_riding", frame, frame_number, tv.two_wheeler,
                    video_source, camera_id,
                    details={"rider_count": tv.rider_count}
                )

        # Draw stats overlay
        self._draw_stats_overlay(annotated)

        return annotated

    def _record_violation(
        self,
        violation_type: str,
        frame: np.ndarray,
        frame_number: int,
        vehicle_detection,
        video_source: str,
        camera_id: int = None,
        details: dict = None,
    ):
        """Record a violation and save evidence images."""
        timestamp = datetime.utcnow()
        ts_str = timestamp.strftime("%Y%m%d_%H%M%S_%f")

        # Save full frame
        full_frame_filename = f"{violation_type}_{ts_str}_full.jpg"
        full_frame_path = os.path.join(
            settings.VIOLATION_IMAGE_DIR, violation_type, full_frame_filename
        )
        cv2.imwrite(full_frame_path, frame)

        # Save vehicle crop
        vehicle_crop_path = None
        if vehicle_detection and vehicle_detection.bbox:
            x1, y1, x2, y2 = vehicle_detection.bbox
            pad = 20
            cx1 = max(0, x1 - pad)
            cy1 = max(0, y1 - pad)
            cx2 = min(frame.shape[1], x2 + pad)
            cy2 = min(frame.shape[0], y2 + pad)
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size > 0:
                crop_filename = f"{violation_type}_{ts_str}_vehicle.jpg"
                vehicle_crop_path = os.path.join(
                    settings.VIOLATION_IMAGE_DIR, violation_type, crop_filename
                )
                cv2.imwrite(vehicle_crop_path, crop)

        # Try plate recognition on the violating vehicle
        plate_number = None
        plate_confidence = None
        plate_crop_path = None

        if self.enable_plate_recognition and vehicle_detection:
            plate_result = self.plate_recognizer.recognize_plate(
                frame, vehicle_detection.bbox
            )
            if plate_result:
                plate_number = plate_result.plate_text
                plate_confidence = plate_result.confidence
                self.stats.plates_recognized += 1

                # Save plate crop
                px1, py1, px2, py2 = plate_result.plate_bbox
                vx1, vy1 = vehicle_detection.bbox[0], vehicle_detection.bbox[1]
                plate_crop = frame[vy1 + py1:vy1 + py2, vx1 + px1:vx1 + px2]
                if plate_crop.size > 0:
                    plate_filename = f"{violation_type}_{ts_str}_plate.jpg"
                    plate_crop_path = os.path.join(
                        settings.VIOLATION_IMAGE_DIR, "plate_crops", plate_filename
                    )
                    cv2.imwrite(plate_crop_path, plate_crop)

        # Create violation record
        record = ViolationRecord(
            violation_type=violation_type,
            frame_number=frame_number,
            timestamp=timestamp,
            confidence=vehicle_detection.confidence if vehicle_detection else 0.0,
            vehicle_bbox=vehicle_detection.bbox if vehicle_detection else (0, 0, 0, 0),
            vehicle_type=vehicle_detection.class_name if vehicle_detection else "unknown",
            plate_number=plate_number,
            plate_confidence=plate_confidence,
            full_frame_path=full_frame_path,
            vehicle_crop_path=vehicle_crop_path,
            plate_crop_path=plate_crop_path,
            details=details,
        )

        self.violations.append(record)

        # Update stats
        if violation_type == "red_light":
            self.stats.red_light_violations += 1
        elif violation_type == "no_helmet":
            self.stats.helmet_violations += 1
        elif violation_type == "triple_riding":
            self.stats.triple_ride_violations += 1

        # Notify via callback
        if self._violation_callback:
            self._violation_callback(record)

        logger.info(
            f"VIOLATION [{violation_type.upper()}] Frame#{frame_number} "
            f"Vehicle: {record.vehicle_type} "
            f"Plate: {plate_number or 'N/A'} "
            f"Confidence: {record.confidence:.2f}"
        )

    def _draw_stats_overlay(self, frame: np.ndarray):
        """Draw processing statistics on the frame."""
        overlay_text = [
            f"Processed: {self.stats.processed_frames} frames",
            f"FPS: {self.stats.processing_fps:.1f}",
            f"Red Light: {self.stats.red_light_violations}",
            f"No Helmet: {self.stats.helmet_violations}",
            f"Triple Ride: {self.stats.triple_ride_violations}",
            f"Plates Read: {self.stats.plates_recognized}",
        ]

        y = 30
        for text in overlay_text:
            cv2.putText(
                frame, text, (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
            )
            y += 25

    def cancel(self):
        """Request cancellation of ongoing processing."""
        self._cancel_requested = True
        logger.info("Processing cancellation requested")

    @property
    def is_processing(self) -> bool:
        return self._is_processing
