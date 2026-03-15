"""
Database models for the Traffic Management System.
Defines tables for violations, cameras, and violation images.
"""

import enum
from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Float, DateTime, Enum, ForeignKey,
    Text, Boolean, JSON
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class ViolationType(str, enum.Enum):
    RED_LIGHT = "red_light"
    NO_HELMET = "no_helmet"
    TRIPLE_RIDING = "triple_riding"


class ViolationStatus(str, enum.Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    DISMISSED = "dismissed"
    CHALLAN_ISSUED = "challan_issued"


class VehicleType(str, enum.Enum):
    CAR = "car"
    MOTORCYCLE = "motorcycle"
    BUS = "bus"
    TRUCK = "truck"
    AUTO_RICKSHAW = "auto_rickshaw"
    BICYCLE = "bicycle"
    UNKNOWN = "unknown"


class Camera(Base):
    """Represents a traffic camera at an intersection."""
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    location = Column(String(255), nullable=False)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    stream_url = Column(String(500), nullable=True)
    is_active = Column(Boolean, default=True)

    # Configuration for this camera's detection zones
    # Stores: traffic_light_roi, stop_line_y, lane_boundaries, etc.
    detection_config = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    violations = relationship("Violation", back_populates="camera")

    def __repr__(self):
        return f"<Camera(id={self.id}, name='{self.name}', location='{self.location}')>"


class Violation(Base):
    """Represents a detected traffic violation."""
    __tablename__ = "violations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    violation_type = Column(Enum(ViolationType), nullable=False, index=True)
    status = Column(Enum(ViolationStatus), default=ViolationStatus.PENDING, index=True)
    vehicle_type = Column(Enum(VehicleType), default=VehicleType.UNKNOWN)

    # Detection metadata
    confidence_score = Column(Float, nullable=False)
    plate_number = Column(String(20), nullable=True, index=True)
    plate_confidence = Column(Float, nullable=True)

    # Location & timing
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    video_source = Column(String(500), nullable=True)
    frame_number = Column(Integer, nullable=True)

    # Bounding box of the violation (x1, y1, x2, y2)
    bbox_x1 = Column(Integer, nullable=True)
    bbox_y1 = Column(Integer, nullable=True)
    bbox_x2 = Column(Integer, nullable=True)
    bbox_y2 = Column(Integer, nullable=True)

    # Additional details stored as JSON
    # e.g., {"rider_count": 3, "helmet_status": [false, false, false]}
    details = Column(JSON, nullable=True)

    # File paths for violation evidence
    full_frame_path = Column(String(500), nullable=True)
    vehicle_crop_path = Column(String(500), nullable=True)
    plate_crop_path = Column(String(500), nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    camera = relationship("Camera", back_populates="violations")
    images = relationship("ViolationImage", back_populates="violation", cascade="all, delete-orphan")

    def __repr__(self):
        return (
            f"<Violation(id={self.id}, type={self.violation_type}, "
            f"plate='{self.plate_number}', confidence={self.confidence_score:.2f})>"
        )

    def to_dict(self):
        return {
            "id": self.id,
            "violation_type": self.violation_type.value if self.violation_type else None,
            "status": self.status.value if self.status else None,
            "vehicle_type": self.vehicle_type.value if self.vehicle_type else None,
            "confidence_score": self.confidence_score,
            "plate_number": self.plate_number,
            "plate_confidence": self.plate_confidence,
            "camera_id": self.camera_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "video_source": self.video_source,
            "frame_number": self.frame_number,
            "bbox": [self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2],
            "details": self.details,
            "full_frame_path": self.full_frame_path,
            "vehicle_crop_path": self.vehicle_crop_path,
            "plate_crop_path": self.plate_crop_path,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ViolationImage(Base):
    """Stores individual images associated with a violation."""
    __tablename__ = "violation_images"

    id = Column(Integer, primary_key=True, autoincrement=True)
    violation_id = Column(Integer, ForeignKey("violations.id"), nullable=False)
    image_type = Column(String(50), nullable=False)  # full_frame, vehicle_crop, plate_crop
    image_path = Column(String(500), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    violation = relationship("Violation", back_populates="images")

    def __repr__(self):
        return f"<ViolationImage(id={self.id}, type='{self.image_type}')>"
