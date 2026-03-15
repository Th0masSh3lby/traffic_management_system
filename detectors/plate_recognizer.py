"""
Number Plate Recognition Module.

Detects and reads vehicle registration plates, optimized for Indian plates.

Indian Number Plate Formats:
- Standard:  KA 01 AB 1234  (State Code + District + Series + Number)
- BH Series: 22 BH 1234 AB  (Year + BH + Number + Series) - for central govt
- Temporary:  KA 01 T 1234
- Diplomatic:  111 CD 22 333

Approach:
1. Detect plate region using image processing (contour detection)
2. Preprocess the plate image (grayscale, threshold, denoise)
3. Use EasyOCR to extract text
4. Post-process with regex to match Indian plate formats
5. Optional: Use Plate Recognizer API for higher accuracy

ANPR API (Plate Recognizer):
- Commercial service: https://platerecognizer.com
- Supports Indian plates with high accuracy
- Pricing: ~$50/month for 2,500 lookups, ~$100/month for 5,000
- Free tier: 2,500 lookups/month (with watermark)
- API returns: plate text, confidence, bounding box, vehicle type
"""

import cv2
import re
import numpy as np
from loguru import logger
from typing import Optional, Tuple, List
from dataclasses import dataclass

from config import settings


@dataclass
class PlateResult:
    """Result of number plate recognition."""
    plate_text: str
    confidence: float
    plate_bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2 relative to vehicle crop
    raw_text: str  # Text before post-processing
    method: str  # "easyocr" or "plate_recognizer_api"


class PlateRecognizer:
    """
    Recognizes Indian vehicle number plates using EasyOCR
    with optional Plate Recognizer API integration.
    """

    # Indian state codes
    INDIAN_STATE_CODES = {
        "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
        "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
        "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
        "RJ", "SK", "TN", "TS", "TR", "UK", "UP", "WB",
    }

    # Regex patterns for Indian plates
    PLATE_PATTERNS = [
        # Standard format: KA 01 AB 1234
        r"([A-Z]{2})\s*(\d{1,2})\s*([A-Z]{1,3})\s*(\d{1,4})",
        # BH series: 22 BH 1234 AB
        r"(\d{2})\s*(BH)\s*(\d{1,4})\s*([A-Z]{1,2})",
        # Partial plates (at least state code + number)
        r"([A-Z]{2})\s*(\d{1,2})\s*\w*\s*(\d{1,4})",
    ]

    def __init__(self):
        self.ocr_reader = None
        self.use_api = settings.PLATE_RECOGNIZER_API_KEY is not None
        self._init_ocr()

    def _init_ocr(self):
        """Initialize EasyOCR reader for English text."""
        try:
            import easyocr
            self.ocr_reader = easyocr.Reader(
                ['en'],
                gpu=settings.YOLO_DEVICE != "cpu",
                verbose=False,
            )
            logger.info("EasyOCR initialized for plate recognition")
        except Exception as e:
            logger.error(f"Failed to initialize EasyOCR: {e}")
            logger.info("Install EasyOCR: pip install easyocr")

    def recognize_plate(
        self,
        frame: np.ndarray,
        vehicle_bbox: Tuple[int, int, int, int],
    ) -> Optional[PlateResult]:
        """
        Detect and read the number plate from a vehicle region.

        Args:
            frame: Full video frame (BGR)
            vehicle_bbox: Vehicle bounding box (x1, y1, x2, y2)

        Returns:
            PlateResult if a plate is found, None otherwise
        """
        x1, y1, x2, y2 = vehicle_bbox

        # Extract vehicle region with padding
        pad = 10
        v_x1 = max(0, x1 - pad)
        v_y1 = max(0, y1 - pad)
        v_x2 = min(frame.shape[1], x2 + pad)
        v_y2 = min(frame.shape[0], y2 + pad)
        vehicle_crop = frame[v_y1:v_y2, v_x1:v_x2]

        if vehicle_crop.size == 0:
            return None

        # Try API first if configured
        if self.use_api:
            result = self._recognize_via_api(vehicle_crop)
            if result:
                return result

        # Fall back to local OCR
        return self._recognize_local(vehicle_crop)

    def _recognize_local(self, vehicle_crop: np.ndarray) -> Optional[PlateResult]:
        """
        Recognize plate using local processing + EasyOCR.

        Steps:
        1. Detect plate region using contour analysis
        2. Preprocess the plate image
        3. Run OCR
        4. Post-process text to match Indian formats
        """
        if self.ocr_reader is None:
            return None

        # Step 1: Find plate region
        plate_region, plate_bbox = self._detect_plate_region(vehicle_crop)

        if plate_region is None:
            # Fall back to using the lower portion of the vehicle
            h, w = vehicle_crop.shape[:2]
            lower_half = vehicle_crop[h // 2:, :]
            plate_region = lower_half
            plate_bbox = (0, h // 2, w, h)

        # Step 2: Preprocess
        processed = self._preprocess_plate(plate_region)

        # Step 3: OCR
        try:
            results = self.ocr_reader.readtext(processed)
            if not results:
                # Try with original (non-processed) image
                results = self.ocr_reader.readtext(plate_region)
        except Exception as e:
            logger.debug(f"OCR error: {e}")
            return None

        if not results:
            return None

        # Step 4: Combine all detected text and post-process
        raw_texts = []
        total_confidence = 0

        for (bbox, text, conf) in results:
            raw_texts.append(text.upper().strip())
            total_confidence += conf

        raw_text = " ".join(raw_texts)
        avg_confidence = total_confidence / len(results) if results else 0

        # Post-process to extract Indian plate number
        plate_text = self._post_process_plate(raw_text)

        if plate_text:
            return PlateResult(
                plate_text=plate_text,
                confidence=avg_confidence,
                plate_bbox=plate_bbox,
                raw_text=raw_text,
                method="easyocr",
            )

        return None

    def _detect_plate_region(
        self, vehicle_crop: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        """
        Detect the number plate region using contour analysis.

        Indian plates are typically rectangular with aspect ratio ~3:1 to 5:1.
        """
        gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)

        # Apply bilateral filter to reduce noise while keeping edges
        filtered = cv2.bilateralFilter(gray, 11, 17, 17)

        # Edge detection
        edges = cv2.Canny(filtered, 30, 200)

        # Dilate to connect nearby edges
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(edges, kernel, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        # Filter contours that look like plates
        candidates = []
        img_area = vehicle_crop.shape[0] * vehicle_crop.shape[1]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < img_area * 0.01 or area > img_area * 0.5:
                continue

            # Approximate contour to polygon
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

            # Plates are roughly rectangular (4 corners)
            if len(approx) >= 4 and len(approx) <= 8:
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = w / h if h > 0 else 0

                # Indian plates: aspect ratio between 2.5 and 6.0
                if 2.0 <= aspect_ratio <= 6.5 and h > 15:
                    candidates.append({
                        "contour": contour,
                        "bbox": (x, y, x + w, y + h),
                        "area": area,
                        "aspect_ratio": aspect_ratio,
                    })

        if not candidates:
            return None, None

        # Sort by area (largest plate-like region)
        candidates.sort(key=lambda c: c["area"], reverse=True)
        best = candidates[0]

        x1, y1, x2, y2 = best["bbox"]
        plate_region = vehicle_crop[y1:y2, x1:x2]

        return plate_region, best["bbox"]

    def _preprocess_plate(self, plate_region: np.ndarray) -> np.ndarray:
        """
        Preprocess the plate image to improve OCR accuracy.

        Steps:
        1. Resize for consistent OCR input
        2. Convert to grayscale
        3. Apply adaptive thresholding
        4. Denoise
        """
        # Resize to standard width
        target_width = 300
        h, w = plate_region.shape[:2]
        if w == 0 or h == 0:
            return plate_region

        scale = target_width / w
        resized = cv2.resize(plate_region, (target_width, int(h * scale)))

        # Grayscale
        if len(resized.shape) == 3:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        else:
            gray = resized

        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, h=10)

        # Adaptive thresholding
        binary = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2
        )

        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        return cleaned

    def _post_process_plate(self, raw_text: str) -> Optional[str]:
        """
        Post-process OCR output to extract valid Indian plate number.

        Handles common OCR errors:
        - O/0 confusion
        - I/1 confusion
        - S/5 confusion
        - B/8 confusion
        """
        # Clean up the text
        text = raw_text.upper().strip()
        text = re.sub(r'[^A-Z0-9\s]', '', text)
        text = re.sub(r'\s+', ' ', text)

        # Common OCR corrections
        corrections = {
            'O': '0', 'I': '1', 'S': '5', 'B': '8',
            'G': '6', 'Z': '2', 'T': '7',
        }

        # Try each pattern
        for pattern in self.PLATE_PATTERNS:
            match = re.search(pattern, text)
            if match:
                plate = match.group(0)
                # Clean up the plate format
                plate = re.sub(r'\s+', ' ', plate).strip()

                # Validate state code if present
                potential_state = plate[:2]
                if potential_state in self.INDIAN_STATE_CODES:
                    return plate

                # Try with OCR corrections on the state code
                corrected_state = potential_state
                for old, new in corrections.items():
                    corrected_state = corrected_state.replace(new, old)
                if corrected_state in self.INDIAN_STATE_CODES:
                    return corrected_state + plate[2:]

        # If no pattern matched, try to extract any alphanumeric sequence
        # that looks plate-like
        alphanums = re.findall(r'[A-Z0-9]{2,}', text)
        if len(alphanums) >= 2:
            combined = ' '.join(alphanums[:4])
            if len(combined) >= 6:
                return combined

        return None

    def _recognize_via_api(self, vehicle_crop: np.ndarray) -> Optional[PlateResult]:
        """
        Recognize plate using Plate Recognizer commercial API.

        API Documentation: https://docs.platerecognizer.com/
        Pricing: Free tier (2,500/month), paid plans from ~$50/month
        """
        try:
            import requests
            import base64

            # Encode image
            _, buffer = cv2.imencode('.jpg', vehicle_crop)
            img_base64 = base64.b64encode(buffer).decode('utf-8')

            response = requests.post(
                'https://api.platerecognizer.com/v1/plate-reader/',
                headers={
                    'Authorization': f'Token {settings.PLATE_RECOGNIZER_API_KEY}',
                },
                data={
                    'upload': f'data:image/jpeg;base64,{img_base64}',
                    'regions': ['in'],  # India
                },
                timeout=10,
            )

            if response.status_code == 200:
                data = response.json()
                results = data.get('results', [])
                if results:
                    plate = results[0]
                    return PlateResult(
                        plate_text=plate['plate'].upper(),
                        confidence=plate['score'],
                        plate_bbox=(
                            int(plate['box']['xmin']),
                            int(plate['box']['ymin']),
                            int(plate['box']['xmax']),
                            int(plate['box']['ymax']),
                        ),
                        raw_text=plate['plate'],
                        method="plate_recognizer_api",
                    )
            else:
                logger.warning(f"Plate Recognizer API error: {response.status_code}")

        except ImportError:
            logger.warning("requests library not installed for Plate Recognizer API")
        except Exception as e:
            logger.error(f"Plate Recognizer API error: {e}")

        return None

    def draw_annotations(
        self,
        frame: np.ndarray,
        vehicle_bbox: Tuple[int, int, int, int],
        plate_result: PlateResult,
    ) -> np.ndarray:
        """Draw plate recognition annotations on the frame."""
        annotated = frame.copy()

        # Draw vehicle bbox
        x1, y1, x2, y2 = vehicle_bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)

        # Draw plate text
        label = f"Plate: {plate_result.plate_text} ({plate_result.confidence:.2f})"
        cv2.putText(
            annotated, label,
            (x1, y2 + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2
        )

        return annotated
