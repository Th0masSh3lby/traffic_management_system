# Intelligent Traffic Management System

An AI-powered traffic violation detection system designed specifically for Indian roads. The system processes video feeds (recorded or live) to automatically detect traffic violations, recognize number plates, and store evidence for enforcement.

---

## What This System Does

This system watches traffic video and automatically catches four types of violations:

**1. Red Light Violation Detection**
The system monitors a traffic signal's color by analyzing a user-defined region of interest (ROI) in HSV color space. It simultaneously tracks vehicles using YOLOv8 object detection with persistent tracking IDs. When the light is red and a tracked vehicle crosses the configured stop line, the system flags it as a violation, captures the full frame, crops the vehicle, and attempts to read the number plate. A smoothing algorithm (majority voting over 5 frames) prevents false triggers from momentary color fluctuations.

**2. No Helmet Detection for Two-Wheelers**
For every motorcycle/scooter detected by YOLO, the system finds associated riders by measuring bounding box overlap and proximity. It then extracts the head region (top 30% of each rider's bounding box) and analyzes it for helmet presence using five features: dark pixel ratio, color saturation, edge density, contour roundness, and color uniformity. These features are weighted and combined into a helmet score. This heuristic approach works as an MVP; for production, swap in a dedicated helmet-detection YOLO model (see the Configuration section).

**3. Triple Riding Detection**
The system counts the number of persons associated with each two-wheeler by analyzing spatial overlap, horizontal alignment, and vertical positioning. If three or more persons are detected on a single motorcycle, it flags a triple-riding violation. The association algorithm accounts for the typical seating arrangement on Indian two-wheelers where riders are stacked front-to-back.

**4. Number Plate Recognition (ANPR)**
For every vehicle involved in a violation, the system attempts to read the number plate. It first detects the plate region using contour analysis (looking for rectangular shapes with 2:1 to 6:1 aspect ratio typical of Indian plates). The detected region is preprocessed (bilateral filter, adaptive thresholding, morphological cleanup) and fed to EasyOCR. Post-processing applies regex matching for Indian plate formats (e.g., `KA 01 AB 1234`) and corrects common OCR errors (O/0, I/1, S/5). Optionally, the system can use the Plate Recognizer commercial API for higher accuracy.

---

## Architecture Overview

```
                    +------------------+
                    |   Video Source   |
                    | (File / Camera)  |
                    +--------+---------+
                             |
                    +--------v---------+
                    |  Video Processor  |  <-- Orchestrates everything
                    |  (Frame by Frame) |
                    +--------+---------+
                             |
              +--------------+--------------+
              |              |              |
     +--------v---+  +------v------+  +----v--------+
     |  Vehicle   |  |  Red Light  |  |   Helmet    |
     |  Detector  |  |  Detector   |  |  Detector   |
     |  (YOLOv8)  |  | (HSV Color) |  | (Head Crop) |
     +--------+---+  +------+------+  +----+--------+
              |              |              |
              |   +----------v----------+   |
              +-->|  Triple Ride Check  |<--+
              |   +---------------------+   |
              |                             |
     +--------v-----------------------------v---+
     |         Plate Recognizer                  |
     |  (EasyOCR / Plate Recognizer API)         |
     +-------------------+----------------------+
                         |
              +----------v-----------+
              |    SQLite Database    |
              |  (Violation Records)  |
              +----------+-----------+
                         |
              +----------v-----------+
              |   FastAPI Web Server  |
              |    + Dashboard UI     |
              +----------------------+
```

**Data Flow per Frame:**
1. Frame is read from video → resized if needed
2. YOLOv8 runs detection with tracking → outputs vehicles, persons, two-wheelers
3. Red light detector checks traffic signal color via HSV analysis of configured ROI
4. If light is red, checks if any tracked vehicle crossed the stop line
5. For each two-wheeler: finds associated riders → checks helmet status → checks rider count
6. For each violation: crops vehicle → runs plate recognition → saves evidence images
7. Violation record is created and stored in database
8. Annotated frame is written to output video

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Object Detection | YOLOv8 (Ultralytics) | Vehicle, person, two-wheeler detection |
| Object Tracking | BoT-SORT (built into YOLOv8) | Persistent IDs across frames |
| OCR | EasyOCR | Indian number plate text extraction |
| Image Processing | OpenCV | Frame manipulation, color analysis, preprocessing |
| Web Framework | FastAPI | REST API and dashboard server |
| Database | SQLite (dev) / PostgreSQL (prod) | Violation records storage |
| ORM | SQLAlchemy 2.0 (async) | Database operations |
| Frontend | HTML + Tailwind CSS + Chart.js | Dashboard UI |
| Logging | Loguru | Structured application logging |

---

## Project Structure

```
traffic_management_system/
├── main.py                          # Application entry point (server + CLI)
├── config.py                        # Configuration management (pydantic-settings)
├── requirements.txt                 # Python dependencies
├── .env.example                     # Environment variable template
├── download_sample_video.py         # Download test video from Pixabay
├── README.md                        # This file
├── HARDWARE_REQUIREMENTS.md         # Hardware specs and implementation guide
│
├── detectors/                       # Detection modules
│   ├── __init__.py
│   ├── vehicle_detector.py          # YOLOv8 vehicle/person detection
│   ├── red_light_detector.py        # Traffic signal state + stop line crossing
│   ├── helmet_detector.py           # Helmet presence analysis on riders
│   ├── triple_ride_detector.py      # Rider count per two-wheeler
│   └── plate_recognizer.py          # Indian number plate OCR
│
├── processing/                      # Video processing pipeline
│   ├── __init__.py
│   └── video_processor.py           # Main orchestrator for all detectors
│
├── database/                        # Database layer
│   ├── __init__.py
│   ├── models.py                    # SQLAlchemy models (Violation, Camera, etc.)
│   └── connection.py                # Async DB engine and session management
│
├── api/                             # REST API
│   ├── __init__.py
│   └── routes.py                    # FastAPI endpoints for CRUD + processing
│
├── templates/                       # Frontend
│   └── index.html                   # Dashboard (single-page app)
│
├── violations/                      # Stored violation evidence (auto-created)
│   ├── red_light/                   # Red light violation images
│   ├── no_helmet/                   # Helmet violation images
│   ├── triple_riding/               # Triple riding violation images
│   └── plate_crops/                 # Cropped number plate images
│
├── models/                          # YOLO model weights (auto-downloaded)
├── logs/                            # Application logs
├── sample_data/                     # Sample videos for testing
└── tests/                           # Test files
```

---

## Setup and Installation (IntelliJ IDEA)

### Prerequisites

- **Python 3.9+** (3.10 or 3.11 recommended)
- **IntelliJ IDEA** with Python plugin (or PyCharm)
- **Git** (optional, for version control)

### Step 1: Clone/Download the Project

Place the `traffic_management_system` folder wherever you keep your projects.

### Step 2: Open in IntelliJ

1. Open IntelliJ IDEA
2. **File → Open** → select the `traffic_management_system` folder
3. IntelliJ will detect it as a Python project

### Step 3: Configure Python Interpreter

1. **File → Project Structure → SDKs**
2. Click **+** → **Add Python SDK** → **New Virtual Environment**
3. Set location to `traffic_management_system/venv`
4. Base interpreter: select your Python 3.10+ installation
5. Click **OK**

Or from terminal:
```bash
cd traffic_management_system
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs: ultralytics (YOLOv8), opencv-python, easyocr, fastapi, sqlalchemy, etc.

**First run note:** YOLOv8 will automatically download the `yolov8n.pt` model weights (~6 MB) on first use. EasyOCR will download language models (~100 MB) on first use.

### Step 5: Configure Environment

```bash
cp .env.example .env
```

Edit `.env` if needed. The defaults work for local development with SQLite.

### Step 6: Download Sample Video

```bash
python download_sample_video.py
```

This downloads a free Indian traffic video from Pixabay (~15 MB).

**Alternative:** Download any traffic video from:
- https://pixabay.com/videos/search/traffic%20india/
- https://www.pexels.com/search/videos/indian%20traffic/
- Kaggle datasets: search "Indian traffic violation"

### Step 7: Run the System

**Option A: Web Dashboard (recommended)**
```bash
python main.py
```
Open `http://localhost:8000` in your browser. Upload a video through the dashboard.

**Option B: CLI Processing**
```bash
python main.py --process sample_data/indian_traffic_sample.mp4
```
Results are saved to the `violations/` folder.

**Option C: IntelliJ Run Configuration**
1. **Run → Edit Configurations → + → Python**
2. Script path: `main.py`
3. Working directory: `traffic_management_system`
4. Python interpreter: your venv
5. Click **Run**

---

## Running IntelliJ with the Right Configuration

### Setting Up a Run Configuration

1. Open **Run → Edit Configurations**
2. Click **+** → **Python**
3. Configure:
   - **Name:** Traffic Management System
   - **Script path:** `/path/to/traffic_management_system/main.py`
   - **Working directory:** `/path/to/traffic_management_system`
   - **Python interpreter:** Select the venv you created
   - **Parameters:** (leave empty for server mode, or `--process sample_data/video.mp4` for CLI)
4. Click **Apply → OK**
5. Click the green **Run** button

### Using the Dashboard

After starting the server:

1. Open `http://localhost:8000` in Chrome/Firefox
2. Click the **Upload & Process** tab
3. Configure detection zones:
   - **Traffic Light ROI:** pixel coordinates of the traffic light in your video
   - **Stop Line Y:** Y pixel position of the stop line
4. Select which detection modules to enable
5. Upload your video and click **Start Processing**
6. Watch real-time progress and violation feed
7. Switch to the **Violations** tab to review detected violations
8. Click any violation card to see full evidence (images, plate number, details)
9. Confirm, dismiss, or issue challan for each violation

---

## How Each Detection Module Works (Detailed)

### Red Light Violation Detection

**Algorithm:**
```
1. CONFIGURE: User sets traffic_light_roi (x1,y1,x2,y2) and stop_line_y
2. FOR EACH FRAME:
   a. Extract the ROI region from the frame
   b. Convert to HSV color space
   c. Create masks for red, green, yellow using HSV thresholds:
      - Red:    H[0-10] or H[160-180], S[100-255], V[100-255]
      - Green:  H[35-85], S[100-255], V[100-255]
      - Yellow: H[15-35], S[100-255], V[100-255]
   d. Count pixels for each color → dominant color = light state
   e. Apply majority voting over last 5 frames for smoothing
3. IF light is RED:
   a. For each tracked vehicle, check if bottom edge crossed stop_line_y
   b. Compare with previous position (was above line, now below)
   c. If crossed → VIOLATION (only flagged once per track ID)
```

**Tuning Tips:**
- Use a frame from your video to measure the exact pixel coordinates of the traffic light
- The stop line should be at the Y position where vehicles would be "in violation"
- Adjust HSV thresholds in `RedLightConfig` if your traffic lights have different brightness

### Helmet Detection

**Algorithm:**
```
1. For each detected motorcycle (YOLO class 3):
   a. Find associated persons using spatial criteria:
      - Vertical overlap > 20% of person height
      - Horizontal distance < 120% of motorcycle width
      - Person's bottom near the motorcycle
   b. For each rider, extract head region (top 30% of person bbox)
   c. Analyze head region using 5 features:
      - Dark pixel ratio (helmets are typically dark): weight 0.20
      - Color saturation (helmets have saturated colors): weight 0.20
      - Edge density (helmets have smooth surfaces): weight 0.15
      - Contour roundness (helmets are rounded): weight 0.25
      - Color uniformity (helmets are uniform in color): weight 0.20
   d. Combined score > threshold → has helmet
2. If any rider on a motorcycle lacks a helmet → VIOLATION
```

**Production Upgrade:** Replace the heuristic head analysis with a YOLOv8 model trained specifically for helmet detection. Several pre-trained models are available on Roboflow Universe and Kaggle.

### Triple Riding Detection

**Algorithm:**
```
1. For each detected motorcycle:
   a. Find all persons within proximity:
      - Horizontal: within 1.5x motorcycle width of center
      - Vertical: overlapping with motorcycle bbox (>15% of smaller area)
      - Not floating above or below the motorcycle
   b. Count associated persons
2. If count >= 3 → TRIPLE RIDING VIOLATION
```

### Number Plate Recognition

**Algorithm:**
```
1. Crop vehicle region from frame (with padding)
2. If Plate Recognizer API is configured → use API (returns plate + confidence)
3. Otherwise, local processing:
   a. DETECT plate region:
      - Bilateral filter → Canny edges → dilate → find contours
      - Filter contours: 4-8 vertices, aspect ratio 2.0-6.5 (Indian plate shape)
      - Select largest qualifying contour
   b. PREPROCESS plate:
      - Resize to 300px width → grayscale → denoise → adaptive threshold
   c. OCR with EasyOCR:
      - Run on processed image, fall back to original if no results
   d. POST-PROCESS text:
      - Clean non-alphanumeric characters
      - Match against Indian plate regex: [A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}
      - Validate state code against known Indian state codes
      - Apply OCR error corrections (O→0, I→1, S→5, etc.)
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Dashboard UI |
| POST | `/api/process-video` | Upload and process a video |
| GET | `/api/processing-status` | Real-time processing status |
| POST | `/api/cancel-processing` | Cancel ongoing processing |
| GET | `/api/violations` | List violations (with filters) |
| GET | `/api/violations/{id}` | Get violation details |
| PATCH | `/api/violations/{id}/status` | Update violation status |
| GET | `/api/violations/{id}/image/{type}` | Get violation image |
| GET | `/api/dashboard/stats` | Dashboard statistics |
| GET | `/api/dashboard/timeline` | Violation timeline data |
| GET | `/api/cameras` | List cameras |
| POST | `/api/cameras` | Add a camera |
| GET | `/api/health` | Health check |

---

## Configuration Reference

All settings can be configured via `.env` file or environment variables:

| Setting | Default | Description |
|---------|---------|-------------|
| `DATABASE_URL` | `sqlite+aiosqlite:///./traffic_violations.db` | Database connection string |
| `YOLO_MODEL` | `yolov8n.pt` | YOLO model variant (n/s/m/l/x) |
| `YOLO_DEVICE` | `cpu` | Inference device (cpu/cuda/mps) |
| `CONFIDENCE_THRESHOLD` | `0.5` | Minimum detection confidence |
| `HELMET_CONFIDENCE` | `0.45` | Helmet detection threshold |
| `FRAME_SKIP` | `3` | Process every Nth frame |
| `PLATE_RECOGNIZER_API_KEY` | None | Commercial ANPR API key (optional) |

---

## ANPR: EasyOCR vs Plate Recognizer API

| Feature | EasyOCR (Default) | Plate Recognizer API |
|---------|-------------------|---------------------|
| Cost | Free (open source) | Free: 2,500/month; Paid: ~$49-99/month |
| Accuracy (Indian plates) | 60-75% | 90-97% |
| Speed | ~200ms/plate (CPU) | ~300ms/plate (network latency) |
| Offline | Yes | No (requires internet) |
| Setup | Automatic | Requires API key from platerecognizer.com |
| Indian plate support | Good (with post-processing) | Excellent (native support) |

To use Plate Recognizer API, sign up at https://platerecognizer.com, get an API key, and add it to your `.env`:
```
PLATE_RECOGNIZER_API_KEY=your_key_here
PLATE_RECOGNIZER_REGION=in
```

---

## Troubleshooting

**"Cannot open video" error:**
Ensure the video file path is correct and the format is supported (MP4, AVI, MOV, MKV).

**Slow processing:**
- Increase `FRAME_SKIP` to 5 or 10
- Use `yolov8n.pt` (nano model)
- If you have an NVIDIA GPU, set `YOLO_DEVICE=cuda`
- If on Apple Silicon Mac, set `YOLO_DEVICE=mps`

**EasyOCR download hangs:**
EasyOCR downloads ~100MB of language models on first use. Ensure internet access.

**No violations detected:**
- Ensure the traffic light ROI coordinates match your video
- Lower `CONFIDENCE_THRESHOLD` to 0.3 for testing
- Check that vehicles are actually visible in the video
- For helmet detection, the system needs clear views of riders

**Port already in use:**
```bash
python main.py --port 8001
```

---

## Future Enhancements

- Live RTSP camera stream support
- Dedicated helmet detection YOLO model (replacing heuristic)
- Speed violation detection using frame-to-frame vehicle tracking
- Wrong-way driving detection
- Automatic challan generation via Parivahan/Vahan API integration
- SMS/Email alerts for violations
- Multi-camera support with central dashboard
- Redis queue for distributed processing
- Docker deployment with GPU support

---

## License

This project is for educational and research purposes. Ensure compliance with local privacy laws (Indian IT Act, 2000) before deploying in production with real traffic cameras.

---

## Datasets and Resources for Testing

**Free Video Sources:**
- Pixabay: https://pixabay.com/videos/search/traffic%20india/
- Pexels: https://www.pexels.com/search/videos/indian%20traffic/

**Indian Traffic Datasets:**
- INDRA Dataset (Kaggle): https://www.kaggle.com/datasets/siddhi17/road-crossing-dataset
- IDD (Indian Driving Dataset): https://idd.insaan.iiit.ac.in/
- Indian Traffic Violation Dataset: https://www.kaggle.com/datasets/khushikyad001/indian-traffic-violation

**Pre-trained Helmet Detection Models:**
- Roboflow Universe: https://universe.roboflow.com (search "helmet detection")
- YOLOv3 Helmet Detection: https://github.com/BlcaKHat/yolov3-Helmet-Detection
