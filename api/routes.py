"""
FastAPI Routes for the Traffic Management System.

Provides REST API endpoints for:
- Video upload and processing
- Violation CRUD operations
- Dashboard data
- Camera management
- Real-time processing status via WebSocket
"""

import os
import shutil
import asyncio
import threading
from datetime import datetime, timedelta
from typing import Optional, List

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Query, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import select, func, desc
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from config import settings
from database.connection import get_db
from database.models import Violation, ViolationType, ViolationStatus, VehicleType, Camera
from processing.video_processor import VideoProcessor, ProcessingStats
from detectors.red_light_detector import RedLightConfig

router = APIRouter()

# Global processor reference for status tracking
_active_processor: Optional[VideoProcessor] = None
_processing_lock = threading.Lock()
_latest_stats: dict = {}
_latest_violations: list = []


# ============================================================
# VIDEO PROCESSING ENDPOINTS
# ============================================================

@router.post("/api/process-video")
async def process_video(
    video: UploadFile = File(...),
    enable_red_light: bool = Query(True),
    enable_helmet: bool = Query(True),
    enable_triple_ride: bool = Query(True),
    enable_plate_recognition: bool = Query(True),
    # Red light config (optional)
    traffic_light_x1: int = Query(0),
    traffic_light_y1: int = Query(0),
    traffic_light_x2: int = Query(100),
    traffic_light_y2: int = Query(200),
    stop_line_y: int = Query(400),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload and process a video file for traffic violations.

    The video is processed in a background thread to avoid blocking.
    Check /api/processing-status for real-time updates.
    """
    global _active_processor, _latest_stats, _latest_violations

    if _active_processor and _active_processor.is_processing:
        raise HTTPException(
            status_code=409,
            detail="A video is already being processed. Wait or cancel first."
        )

    # Save uploaded video
    video_dir = os.path.join(settings.BASE_DIR, "sample_data")
    os.makedirs(video_dir, exist_ok=True)
    video_path = os.path.join(video_dir, video.filename)

    with open(video_path, "wb") as f:
        shutil.copyfileobj(video.file, f)

    logger.info(f"Video uploaded: {video_path} ({os.path.getsize(video_path)} bytes)")

    # Configure red light detection
    red_light_config = RedLightConfig(
        traffic_light_roi=(traffic_light_x1, traffic_light_y1,
                          traffic_light_x2, traffic_light_y2),
        stop_line_y=stop_line_y,
    )

    # Output annotated video
    output_video_path = os.path.join(
        settings.VIOLATION_IMAGE_DIR,
        f"annotated_{video.filename}"
    )

    # Create processor
    processor = VideoProcessor(
        red_light_config=red_light_config,
        enable_red_light=enable_red_light,
        enable_helmet=enable_helmet,
        enable_triple_ride=enable_triple_ride,
        enable_plate_recognition=enable_plate_recognition,
    )

    _latest_stats = {}
    _latest_violations = []

    def on_progress(data):
        global _latest_stats
        _latest_stats = data

    def on_violation(record):
        global _latest_violations
        _latest_violations.append({
            "type": record.violation_type,
            "frame": record.frame_number,
            "vehicle": record.vehicle_type,
            "plate": record.plate_number,
            "confidence": record.confidence,
            "timestamp": record.timestamp.isoformat(),
        })

    processor.set_callbacks(
        progress_callback=on_progress,
        violation_callback=on_violation,
    )

    _active_processor = processor

    # Run processing in background thread
    def run_processing():
        try:
            stats = processor.process_video(
                video_path=video_path,
                output_video_path=output_video_path,
            )
            # Save violations to database (synchronous context)
            _save_violations_sync(processor.violations, video_path)
        except Exception as e:
            logger.error(f"Processing failed: {e}")

    thread = threading.Thread(target=run_processing, daemon=True)
    thread.start()

    return {
        "status": "processing_started",
        "video": video.filename,
        "message": "Video processing started. Check /api/processing-status for updates.",
    }


@router.get("/api/processing-status")
async def get_processing_status():
    """Get current video processing status and real-time stats."""
    global _active_processor, _latest_stats, _latest_violations

    if _active_processor is None:
        return {"status": "idle", "message": "No processing in progress"}

    is_running = _active_processor.is_processing

    return {
        "status": "processing" if is_running else "completed",
        "stats": _latest_stats,
        "recent_violations": _latest_violations[-20:],  # Last 20 violations
        "total_violations": len(_latest_violations),
    }


@router.post("/api/cancel-processing")
async def cancel_processing():
    """Cancel ongoing video processing."""
    global _active_processor
    if _active_processor and _active_processor.is_processing:
        _active_processor.cancel()
        return {"status": "cancellation_requested"}
    return {"status": "no_processing_to_cancel"}


# ============================================================
# VIOLATION ENDPOINTS
# ============================================================

@router.get("/api/violations")
async def get_violations(
    violation_type: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    plate_number: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    """
    Get violations with filtering and pagination.
    """
    query = select(Violation).order_by(desc(Violation.timestamp))

    # Apply filters
    if violation_type:
        query = query.where(Violation.violation_type == violation_type)
    if status:
        query = query.where(Violation.status == status)
    if plate_number:
        query = query.where(Violation.plate_number.ilike(f"%{plate_number}%"))
    if start_date:
        query = query.where(Violation.timestamp >= datetime.fromisoformat(start_date))
    if end_date:
        query = query.where(Violation.timestamp <= datetime.fromisoformat(end_date))

    # Count total
    count_query = select(func.count()).select_from(Violation)
    if violation_type:
        count_query = count_query.where(Violation.violation_type == violation_type)
    total_result = await db.execute(count_query)
    total = total_result.scalar()

    # Paginate
    offset = (page - 1) * per_page
    query = query.offset(offset).limit(per_page)

    result = await db.execute(query)
    violations = result.scalars().all()

    return {
        "violations": [v.to_dict() for v in violations],
        "total": total,
        "page": page,
        "per_page": per_page,
        "total_pages": (total + per_page - 1) // per_page if total else 0,
    }


@router.get("/api/violations/{violation_id}")
async def get_violation(violation_id: int, db: AsyncSession = Depends(get_db)):
    """Get a specific violation by ID."""
    result = await db.execute(select(Violation).where(Violation.id == violation_id))
    violation = result.scalar_one_or_none()
    if not violation:
        raise HTTPException(status_code=404, detail="Violation not found")
    return violation.to_dict()


@router.patch("/api/violations/{violation_id}/status")
async def update_violation_status(
    violation_id: int,
    new_status: str = Query(...),
    db: AsyncSession = Depends(get_db),
):
    """Update the status of a violation (confirm, dismiss, issue challan)."""
    result = await db.execute(select(Violation).where(Violation.id == violation_id))
    violation = result.scalar_one_or_none()
    if not violation:
        raise HTTPException(status_code=404, detail="Violation not found")

    try:
        violation.status = ViolationStatus(new_status)
        await db.commit()
        return {"status": "updated", "violation_id": violation_id, "new_status": new_status}
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status. Must be one of: {[s.value for s in ViolationStatus]}"
        )


@router.get("/api/violations/{violation_id}/image/{image_type}")
async def get_violation_image(violation_id: int, image_type: str, db: AsyncSession = Depends(get_db)):
    """Get a violation evidence image."""
    result = await db.execute(select(Violation).where(Violation.id == violation_id))
    violation = result.scalar_one_or_none()
    if not violation:
        raise HTTPException(status_code=404, detail="Violation not found")

    path_map = {
        "full_frame": violation.full_frame_path,
        "vehicle_crop": violation.vehicle_crop_path,
        "plate_crop": violation.plate_crop_path,
    }

    image_path = path_map.get(image_type)
    if not image_path or not os.path.exists(image_path):
        raise HTTPException(status_code=404, detail=f"Image not found: {image_type}")

    return FileResponse(image_path, media_type="image/jpeg")


# ============================================================
# DASHBOARD / STATISTICS ENDPOINTS
# ============================================================

@router.get("/api/dashboard/stats")
async def get_dashboard_stats(db: AsyncSession = Depends(get_db)):
    """Get summary statistics for the dashboard."""

    # Total violations by type
    type_counts = {}
    for vtype in ViolationType:
        result = await db.execute(
            select(func.count()).select_from(Violation).where(
                Violation.violation_type == vtype
            )
        )
        type_counts[vtype.value] = result.scalar()

    # Total violations
    total_result = await db.execute(select(func.count()).select_from(Violation))
    total = total_result.scalar()

    # Violations today
    today = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    today_result = await db.execute(
        select(func.count()).select_from(Violation).where(Violation.timestamp >= today)
    )
    today_count = today_result.scalar()

    # Violations by status
    status_counts = {}
    for status in ViolationStatus:
        result = await db.execute(
            select(func.count()).select_from(Violation).where(
                Violation.status == status
            )
        )
        status_counts[status.value] = result.scalar()

    # Plates recognized
    plates_result = await db.execute(
        select(func.count()).select_from(Violation).where(
            Violation.plate_number.isnot(None)
        )
    )
    plates_count = plates_result.scalar()

    # Recent violations (last 10)
    recent_result = await db.execute(
        select(Violation).order_by(desc(Violation.timestamp)).limit(10)
    )
    recent = [v.to_dict() for v in recent_result.scalars().all()]

    return {
        "total_violations": total,
        "violations_today": today_count,
        "by_type": type_counts,
        "by_status": status_counts,
        "plates_recognized": plates_count,
        "recent_violations": recent,
    }


@router.get("/api/dashboard/timeline")
async def get_violation_timeline(
    days: int = Query(7, ge=1, le=90),
    db: AsyncSession = Depends(get_db),
):
    """Get violation counts grouped by day for timeline chart."""
    start_date = datetime.utcnow() - timedelta(days=days)

    result = await db.execute(
        select(Violation).where(Violation.timestamp >= start_date).order_by(Violation.timestamp)
    )
    violations = result.scalars().all()

    # Group by date
    timeline = {}
    for v in violations:
        date_key = v.timestamp.strftime("%Y-%m-%d")
        if date_key not in timeline:
            timeline[date_key] = {"red_light": 0, "no_helmet": 0, "triple_riding": 0}
        if v.violation_type:
            timeline[date_key][v.violation_type.value] += 1

    return {"timeline": timeline, "days": days}


# ============================================================
# CAMERA MANAGEMENT
# ============================================================

@router.get("/api/cameras")
async def get_cameras(db: AsyncSession = Depends(get_db)):
    """Get all configured cameras."""
    result = await db.execute(select(Camera))
    cameras = result.scalars().all()
    return {
        "cameras": [
            {
                "id": c.id,
                "name": c.name,
                "location": c.location,
                "is_active": c.is_active,
                "detection_config": c.detection_config,
            }
            for c in cameras
        ]
    }


@router.post("/api/cameras")
async def create_camera(
    name: str = Query(...),
    location: str = Query(...),
    db: AsyncSession = Depends(get_db),
):
    """Create a new camera configuration."""
    camera = Camera(name=name, location=location)
    db.add(camera)
    await db.commit()
    return {"status": "created", "camera_id": camera.id}


# ============================================================
# UTILITY ENDPOINTS
# ============================================================

@router.get("/api/health")
async def health_check():
    """System health check."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0",
    }


@router.get("/api/violation-images/{path:path}")
async def serve_violation_image(path: str):
    """Serve violation images from the violations directory."""
    full_path = os.path.join(settings.VIOLATION_IMAGE_DIR, path)
    if not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(full_path, media_type="image/jpeg")


# ============================================================
# HELPERS
# ============================================================

def _save_violations_sync(violations: list, video_source: str):
    """Save violations to database (called from background thread)."""
    from database.connection import engine
    from sqlalchemy.orm import Session
    from sqlalchemy import create_engine

    # Create sync engine for thread context
    sync_url = settings.DATABASE_URL.replace("+aiosqlite", "").replace("+asyncpg", "+psycopg2")
    sync_engine = create_engine(sync_url)

    with Session(sync_engine) as session:
        for record in violations:
            v = Violation(
                violation_type=ViolationType(record.violation_type),
                status=ViolationStatus.PENDING,
                vehicle_type=_map_vehicle_type(record.vehicle_type),
                confidence_score=record.confidence,
                plate_number=record.plate_number,
                plate_confidence=record.plate_confidence,
                timestamp=record.timestamp,
                video_source=video_source,
                frame_number=record.frame_number,
                bbox_x1=record.vehicle_bbox[0],
                bbox_y1=record.vehicle_bbox[1],
                bbox_x2=record.vehicle_bbox[2],
                bbox_y2=record.vehicle_bbox[3],
                details=record.details,
                full_frame_path=record.full_frame_path,
                vehicle_crop_path=record.vehicle_crop_path,
                plate_crop_path=record.plate_crop_path,
            )
            session.add(v)

        session.commit()
        logger.info(f"Saved {len(violations)} violations to database")


def _map_vehicle_type(class_name: str) -> VehicleType:
    """Map YOLO class name to VehicleType enum."""
    mapping = {
        "car": VehicleType.CAR,
        "motorcycle": VehicleType.MOTORCYCLE,
        "bus": VehicleType.BUS,
        "truck": VehicleType.TRUCK,
    }
    return mapping.get(class_name, VehicleType.UNKNOWN)
