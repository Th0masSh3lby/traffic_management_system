"""
Intelligent Traffic Management System - Main Application Entry Point.

This is the main FastAPI application that serves:
1. REST API for video processing and violation management
2. Web dashboard for monitoring and reviewing violations
3. Static file serving for violation evidence images

Usage:
    # Start the server
    python main.py

    # Or with uvicorn directly
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

    # Process a video via CLI (without starting the server)
    python main.py --process path/to/video.mp4
"""

import os
import sys
import argparse
import asyncio
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from config import settings, ensure_directories
from database.connection import init_db
from api.routes import router


# ============================================================
# LOGGING SETUP
# ============================================================

def setup_logging():
    """Configure loguru for the application."""
    os.makedirs(settings.LOG_DIR, exist_ok=True)

    # Remove default handler
    logger.remove()

    # Console handler
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
        level=settings.LOG_LEVEL,
        colorize=True,
    )

    # File handler
    logger.add(
        settings.LOG_FILE,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        compression="zip",
    )


# ============================================================
# FASTAPI APPLICATION
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown events."""
    # Startup
    setup_logging()
    ensure_directories()
    await init_db()
    logger.info("=" * 60)
    logger.info("  Intelligent Traffic Management System")
    logger.info("  AI-Powered Violation Detection for Indian Roads")
    logger.info("=" * 60)
    logger.info(f"  Server: http://{settings.HOST}:{settings.PORT}")
    logger.info(f"  Dashboard: http://localhost:{settings.PORT}")
    logger.info(f"  YOLO Model: {settings.YOLO_MODEL}")
    logger.info(f"  Device: {settings.YOLO_DEVICE}")
    logger.info(f"  Database: {settings.DATABASE_URL}")
    logger.info("=" * 60)

    yield

    # Shutdown
    logger.info("Shutting down Traffic Management System...")


app = FastAPI(
    title="Intelligent Traffic Management System",
    description="AI-powered traffic violation detection for Indian roads",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router)

# Templates
templates = Jinja2Templates(directory="templates")

# Static files for violations
os.makedirs(settings.VIOLATION_IMAGE_DIR, exist_ok=True)
app.mount("/static/violations", StaticFiles(directory=settings.VIOLATION_IMAGE_DIR), name="violations")

# Static assets (CSS, JS)
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")


# ============================================================
# DASHBOARD ROUTE
# ============================================================

@app.get("/")
async def dashboard(request: Request):
    """Serve the main dashboard."""
    return templates.TemplateResponse("index.html", {"request": request})


# ============================================================
# CLI MODE: Process video without starting server
# ============================================================

def process_video_cli(video_path: str, output_path: str = None):
    """Process a video file from the command line."""
    from processing.video_processor import VideoProcessor
    from detectors.red_light_detector import RedLightConfig

    setup_logging()
    ensure_directories()

    if not os.path.exists(video_path):
        logger.error(f"Video file not found: {video_path}")
        sys.exit(1)

    logger.info(f"Processing video: {video_path}")

    # Default red light config (user should customize for their camera)
    config = RedLightConfig(
        traffic_light_roi=(50, 20, 150, 180),
        stop_line_y=400,
    )

    processor = VideoProcessor(
        red_light_config=config,
        enable_red_light=True,
        enable_helmet=True,
        enable_triple_ride=True,
        enable_plate_recognition=True,
    )

    if not output_path:
        base = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(settings.VIOLATION_IMAGE_DIR, f"annotated_{base}.mp4")

    stats = processor.process_video(
        video_path=video_path,
        output_video_path=output_path,
    )

    logger.info("\n" + "=" * 50)
    logger.info("  PROCESSING COMPLETE")
    logger.info("=" * 50)
    logger.info(f"  Frames processed: {stats.processed_frames}")
    logger.info(f"  Processing FPS:   {stats.processing_fps:.1f}")
    logger.info(f"  Red Light:        {stats.red_light_violations}")
    logger.info(f"  No Helmet:        {stats.helmet_violations}")
    logger.info(f"  Triple Riding:    {stats.triple_ride_violations}")
    logger.info(f"  Plates Read:      {stats.plates_recognized}")
    logger.info(f"  Output video:     {output_path}")
    logger.info(f"  Violation images: {settings.VIOLATION_IMAGE_DIR}")
    logger.info("=" * 50)

    # Print violations
    for v in processor.violations:
        logger.info(
            f"  [{v.violation_type.upper()}] Frame#{v.frame_number} "
            f"Vehicle: {v.vehicle_type} "
            f"Plate: {v.plate_number or 'N/A'}"
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Intelligent Traffic Management System"
    )
    parser.add_argument(
        "--process", "-p",
        type=str,
        help="Process a video file (CLI mode, no server)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output path for annotated video (used with --process)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=settings.HOST,
        help=f"Server host (default: {settings.HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=settings.PORT,
        help=f"Server port (default: {settings.PORT})",
    )

    args = parser.parse_args()

    if args.process:
        # CLI mode: process video and exit
        process_video_cli(args.process, args.output)
    else:
        # Server mode: start FastAPI server with dashboard
        uvicorn.run(
            "main:app",
            host=args.host,
            port=args.port,
            reload=settings.DEBUG,
            log_level=settings.LOG_LEVEL.lower(),
        )
