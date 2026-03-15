"""
Configuration management for the Traffic Management System.
Uses pydantic-settings to load from .env file and environment variables.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    # --- Database ---
    DATABASE_URL: str = "sqlite+aiosqlite:///./traffic_violations.db"

    # --- Server ---
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True

    # --- Detection Thresholds ---
    CONFIDENCE_THRESHOLD: float = 0.5
    HELMET_CONFIDENCE: float = 0.45
    PLATE_CONFIDENCE: float = 0.4

    # --- YOLO Model Settings ---
    YOLO_MODEL: str = "yolov8n.pt"  # nano model for speed; use yolov8s.pt or yolov8m.pt for accuracy
    YOLO_DEVICE: str = "cpu"  # "cpu", "cuda", "mps" (for Apple Silicon)

    # --- Video Processing ---
    FRAME_SKIP: int = 3  # Process every Nth frame for performance
    MAX_VIDEO_SIZE_MB: int = 500
    PROCESS_RESOLUTION_WIDTH: int = 1280
    PROCESS_RESOLUTION_HEIGHT: int = 720

    # --- Storage Paths ---
    BASE_DIR: str = str(Path(__file__).parent)
    VIOLATION_IMAGE_DIR: str = "./violations"
    MODEL_DIR: str = "./models"
    LOG_DIR: str = "./logs"

    # --- Optional: Plate Recognizer API ---
    PLATE_RECOGNIZER_API_KEY: Optional[str] = None
    PLATE_RECOGNIZER_REGION: str = "in"  # India

    # --- Logging ---
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "./logs/traffic_system.log"

    # --- COCO Class IDs (for reference) ---
    # 0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck

    # Vehicle class IDs from COCO dataset
    VEHICLE_CLASSES: list = [2, 3, 5, 7]  # car, motorcycle, bus, truck
    TWO_WHEELER_CLASSES: list = [3]  # motorcycle
    PERSON_CLASS: int = 0

    # --- Indian Number Plate Formats ---
    # Standard: XX 00 XX 0000 (e.g., KA 01 AB 1234)
    # BH series: 00 BH 0000 XX (e.g., 22 BH 1234 AB)
    INDIAN_PLATE_REGEX: str = r"[A-Z]{2}\s?\d{1,2}\s?[A-Z]{1,3}\s?\d{1,4}"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Singleton settings instance
settings = Settings()


def ensure_directories():
    """Create required directories if they don't exist."""
    dirs = [
        settings.VIOLATION_IMAGE_DIR,
        settings.MODEL_DIR,
        settings.LOG_DIR,
        os.path.join(settings.VIOLATION_IMAGE_DIR, "red_light"),
        os.path.join(settings.VIOLATION_IMAGE_DIR, "no_helmet"),
        os.path.join(settings.VIOLATION_IMAGE_DIR, "triple_riding"),
        os.path.join(settings.VIOLATION_IMAGE_DIR, "plate_crops"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
