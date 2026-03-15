# Hardware Requirements & Implementation Guide

## Premium Build: INR 10,00,000 Budget — Single Intersection

A comprehensive guide for deploying the Intelligent Traffic Management System at a real Indian intersection using high-end, production-grade equipment. This document covers hardware selection with exact model numbers, networking, power, installation, and a complete step-by-step implementation plan.

---

## System Architecture: How Everything Connects

```
                    INTERSECTION (Field Layer)
┌──────────────────────────────────────────────────────────────────────┐
│                                                                      │
│   [Cam 1: 8MP Fixed]  [Cam 2: 8MP Fixed]  [Cam 3: 8MP Fixed]       │
│         │                    │                    │                   │
│   [Cam 4: 8MP Fixed]  [Cam 5: ANPR Dedicated]  [Cam 6: PTZ 4MP]    │
│         │                    │                    │                   │
│         └────────┬───────────┴──────────┬─────────┘                  │
│                  │                      │                             │
│    ┌─────────────▼──────────────────────▼────────────┐               │
│    │    Industrial 16-Port Managed PoE+ Switch        │               │
│    │    (All cameras via single Cat6A cable each)     │               │
│    └───────┬──────────────────────┬──────────────────┘               │
│            │                      │                                   │
│   ┌────────▼────────┐    ┌───────▼──────────┐                        │
│   │  NVIDIA Jetson   │    │  8-Ch AI NVR      │                       │
│   │  AGX Orin 64GB   │    │  (Redundant        │                       │
│   │                  │    │   Recording)       │                       │
│   │  - AI Inference  │    │  - 2x 8TB HDD     │                       │
│   │  - YOLOv8 (GPU)  │    │  - 24/7 Recording │                       │
│   │  - FastAPI Server │    └──────────────────┘                       │
│   │  - 2TB NVMe SSD  │                                               │
│   └────────┬─────────┘                                               │
│            │                                                          │
│   ┌────────▼──────────────────┐    ┌──────────────────────┐          │
│   │  Industrial 5G/4G Router  │    │  Solar + UPS Backup   │          │
│   │  (Dual SIM Failover)      │    │  200W Panel + 1500VA  │          │
│   └────────┬──────────────────┘    │  Smart-UPS + Battery  │          │
│            │                       └──────────────────────┘          │
└────────────┼─────────────────────────────────────────────────────────┘
             │
             │ 5G / Fiber Uplink (encrypted VPN)
             │
┌────────────▼─────────────────────────────────────────────────────────┐
│                    CONTROL ROOM / CLOUD                               │
│                                                                      │
│   ┌──────────────┐  ┌──────────────┐  ┌────────────────────────┐    │
│   │  Synology NAS │  │  PostgreSQL  │  │  Web Dashboard          │    │
│   │  DS224+ (8TB) │  │  Database    │  │  (FastAPI + Dashboard)  │    │
│   │  RAID 1       │  │  Server      │  │  Accessible via VPN     │    │
│   └──────────────┘  └──────────────┘  └────────────────────────┘    │
│                                                                      │
│   ┌──────────────────────────────────────────────────────────────┐   │
│   │  15" Outdoor LED Display (at intersection)                    │   │
│   │  Shows: violation count, awareness messages, plate alerts     │   │
│   └──────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────┘
```

**Why this architecture?**

The design uses edge computing at the intersection. Each camera feed is processed locally on the Jetson AGX Orin using GPU-accelerated YOLOv8 inference. Only violation metadata (JSON, ~1 KB) and cropped evidence images (~50-200 KB each) are sent to the central server. A single 1080p camera at 30 FPS generates roughly 4 Mbps of raw video; by processing at the edge, the uplink requirement drops to under 500 Kbps. The NVR acts as a redundant backup, recording all camera feeds 24/7 to local HDDs so that raw footage is always available for manual review or legal evidence, even if the AI pipeline misses something.

---

## Complete Bill of Materials (BOM)

### CATEGORY 1: CAMERAS — INR 2,65,000

The camera setup uses six cameras total: four 8MP fixed bullet cameras covering each approach lane, one dedicated ANPR camera optimized for plate reading, and one PTZ camera for operator-controlled monitoring and overview recording.

**Why 6 cameras for one intersection?** Indian intersections typically have 4 approach roads. Each fixed camera covers one approach, catching vehicles head-on (best angle for plates and rider identification). The ANPR camera has a narrow field of view with specialized IR illumination for night plate reading. The PTZ provides a 360-degree overview and can zoom in on specific incidents.

| # | Item | Model | Specs | Qty | Unit Price (INR) | Total (INR) |
|---|------|-------|-------|-----|-----------------|-------------|
| 1 | 8MP Fixed Bullet (AI) | Hikvision DS-2CD2T86G2-ISU/SL | 8MP, AcuSense AI, ColorVu (full-color night), 120dB WDR, built-in mic + speaker, IP67, IK10 vandal-proof, PoE, 2.8-12mm motorized varifocal | 4 | 25,000 | 1,00,000 |
| 2 | ANPR Camera | Hikvision DS-2CD7A26G0/P-IZS | 2MP dedicated ANPR, built-in IR LED for plate illumination, 8-32mm motorized lens, captures plates at 0-200 km/h, auto-exposure for headlights | 1 | 65,000 | 65,000 |
| 3 | PTZ Camera | Hikvision DS-2DE4A425IWG-E | 4MP, 25x optical zoom, 100m IR, 360 degree continuous pan, auto-tracking, IP67, PoE+ | 1 | 50,000 | 50,000 |
| 4 | Camera Housings | Stainless steel sun shields | For all fixed cameras, reduces overheating in Indian summers | 4 | 3,000 | 12,000 |
| 5 | Camera Mounts | Heavy-duty adjustable wall/pole brackets | Stainless steel, corrosion-resistant | 6 | 2,500 | 15,000 |
| 6 | Lens Cleaning Kit | Automated wiper system | For ANPR + PTZ cameras (keeps lens clean in dusty conditions) | 2 | 5,000 | 10,000 |
| | | | | | **Subtotal** | **2,52,000** |

**Why these specific models?**

The DS-2CD2T86G2-ISU/SL is Hikvision's flagship surveillance camera with built-in AcuSense AI (reduces false alarms from animals, leaves, shadows), ColorVu technology (full-color footage even at night using warm supplemental LEDs instead of IR), and 120 dB true WDR (handles the extreme sun/shadow contrast at Indian intersections). The 8-32mm motorized varifocal lens allows remote adjustment after installation, so you don't need to physically climb the pole to re-aim.

The dedicated ANPR camera (DS-2CD7A26G0/P-IZS) is purpose-built for plate recognition with specialized IR illumination at 850nm wavelength that makes reflective plates glow while reducing headlight glare. This dramatically improves plate read rates at night compared to using a general-purpose camera.

**Alternative Premium Cameras (if Hikvision is unavailable):**
- **Axis P1468-LE:** Premium Swedish brand, ~₹80,000 each. Superior analytics but 3x the price for similar specs.
- **Dahua DH-IPC-HFW5849T1-ASE-LED:** 8MP full-color, ~₹15,000 each. Excellent value alternative.
- **Bosch DINION IP 5000i:** German engineering, ~₹45,000 each. Used in European traffic systems.

---

### CATEGORY 2: EDGE COMPUTE — INR 3,50,000

The compute platform is the most critical component. It runs all AI models (YOLOv8 for detection, EasyOCR for plates, helmet classifier) simultaneously on 6 camera feeds in real-time.

| # | Item | Model | Specs | Qty | Unit Price (INR) | Total (INR) |
|---|------|-------|-------|-----|-----------------|-------------|
| 7 | Edge AI Computer | NVIDIA Jetson AGX Orin 64GB Developer Kit | 2048 CUDA cores, 64 Tensor cores, 64GB LPDDR5, 275 TOPS AI performance, supports 8 concurrent camera streams, Ubuntu 22.04 | 1 | 3,20,000 | 3,20,000 |
| 8 | NVMe SSD | Samsung 990 PRO 2TB | For OS, models, database, violation images. Sequential read 7,450 MB/s | 1 | 15,000 | 15,000 |
| 9 | Heatsink + Fan | Noctua active cooling kit | Custom mount for Jetson, keeps GPU temp below 70 degrees C in Indian heat | 1 | 5,000 | 5,000 |
| 10 | USB Coral TPU | Google Coral USB Accelerator | Secondary inference device for helmet detection model (offloads from main GPU) | 1 | 8,000 | 8,000 |
| | | | | | **Subtotal** | **3,48,000** |

**Why the Jetson AGX Orin 64GB?**

At 275 TOPS (Tera Operations Per Second) of AI performance, this is the most powerful edge AI computer available. For our use case, it provides:
- **6 camera streams at 30 FPS** processed simultaneously through YOLOv8m (medium model, higher accuracy than nano)
- **64GB RAM** allows loading multiple AI models: YOLOv8 for vehicles, a separate helmet detection model, EasyOCR, and the plate detection pipeline all running concurrently without swapping
- **TensorRT optimization** converts PyTorch models to optimized INT8 inference, yielding 3-5x speedup over CPU
- **Future-proof:** Can scale to 4 intersections worth of cameras from a single box, or run larger/more accurate AI models as they become available

**Performance benchmarks on Jetson AGX Orin:**
- YOLOv8n (nano): 180+ FPS per stream
- YOLOv8s (small): 120+ FPS per stream
- YOLOv8m (medium, recommended for this build): 80+ FPS per stream
- YOLOv8l (large): 45+ FPS per stream
- EasyOCR per plate: ~50ms
- Total pipeline (detect + track + helmet + plate): ~25ms per frame

**Alternative Compute Options:**

| Alternative | TOPS | RAM | Price | Trade-off |
|-------------|------|-----|-------|-----------|
| Jetson Orin NX 16GB | 100 | 16GB | ₹85,000 | Handles 4 cameras max; saves ₹2,35,000 for more cameras/infrastructure |
| Jetson AGX Orin 32GB | 200 | 32GB | ₹2,00,000 | Slightly less headroom, saves ₹1,20,000 |
| Mini PC + RTX 4060 Ti | ~120 | 32GB | ₹1,20,000 | Higher power draw (200W vs 40W), louder, harder to weatherproof |

If you want to reallocate budget from compute to cameras/infrastructure, the **Orin NX 16GB at ₹85,000** is still excellent for a single intersection and frees up ₹2,35,000.

---

### CATEGORY 3: RECORDING & STORAGE — INR 98,000

The system uses a three-tier storage strategy: the NVR records all raw footage 24/7 (legal evidence), the Jetson SSD stores violation data and AI outputs, and the NAS provides long-term networked backup.

| # | Item | Model | Specs | Qty | Unit Price (INR) | Total (INR) |
|---|------|-------|-------|-----|-----------------|-------------|
| 11 | Network Video Recorder | Hikvision DS-7608NXI-K2/8P | 8-channel AI NVR with built-in 8-port PoE, 4K recording, AcuSense analytics, H.265+ compression | 1 | 30,000 | 30,000 |
| 12 | Surveillance HDD | WD Purple Pro 8TB (WD8001PURP) | Designed for 24/7 AI surveillance, 550 TB/year workload, 256MB cache | 2 | 18,000 | 36,000 |
| 13 | NAS (Control Room) | Synology DS224+ | 2-bay NAS, Intel Celeron J4125, 2GB RAM, RAID 1 mirroring, remote access via QuickConnect | 1 | 28,000 | 28,000 |
| 14 | NAS HDD | Seagate IronWolf 4TB | NAS-optimized, 3 year warranty | 2 | 9,000 | 4,000 |
| | | | | | **Subtotal** | **98,000** |

**Storage capacity math:**
- 6 cameras x 8MP x 30fps x H.265+ = ~8 Mbps per camera = ~48 Mbps total
- Daily raw footage: 48 Mbps x 86,400 seconds = ~518 GB/day
- 2x 8TB RAID 1 = 8TB usable = ~15 days of continuous recording
- With motion-based recording (typical: 30% of day has motion): **~50 days of footage**
- Violation images on NAS: at 200 violations/day x 200KB = 40 MB/day = **practically unlimited**

**Why a separate NVR when the Jetson can record?**
Redundancy. If the Jetson crashes, freezes, or gets a software update, the NVR independently keeps recording. For legal proceedings in Indian courts, having tamper-proof NVR footage with embedded timestamps is essential. The NVR also has hardware H.265+ encoding that's more efficient than software encoding.

---

### CATEGORY 4: NETWORKING — INR 78,000

Industrial-grade networking ensures 24/7 reliability with failover connectivity.

| # | Item | Model | Specs | Qty | Unit Price (INR) | Total (INR) |
|---|------|-------|-------|-----|-----------------|-------------|
| 15 | Managed PoE Switch | Hikvision DS-3E1518P-SI | 16-port managed PoE+, 240W PoE budget, VLAN support, QoS, web management | 1 | 22,000 | 22,000 |
| 16 | Industrial 4G/5G Router | Teltonika RUTX50 | Dual SIM 5G, 4x Gigabit LAN, WiFi 5, GPS, industrial -40 to 75 degree C operating range, VPN, failover between SIM1 and SIM2 | 1 | 30,000 | 30,000 |
| 17 | Cat6A Outdoor Cable | Polycab/Finolex Cat6A STP | Shielded, UV-resistant jacket, outdoor rated, 200m drum | 1 | 10,000 | 10,000 |
| 18 | Fiber Media Converter | TP-Link MC220L (pair) | Gigabit, for future fiber uplink | 2 | 2,500 | 5,000 |
| 19 | Network Accessories | RJ45 connectors, crimping kit, cable ties, conduit | Outdoor-rated connectors with weatherproof boots | 1 | 5,000 | 5,000 |
| 20 | Surge Protector (Network) | Ubiquiti ETH-SP-G2 | Gigabit PoE surge protector, per-camera | 6 | 1,000 | 6,000 |
| | | | | | **Subtotal** | **78,000** |

**Why managed PoE+ switch?**
The managed switch provides VLAN isolation (separate camera traffic from management traffic), QoS prioritization (ensures AI processing gets priority bandwidth), and remote management (reboot individual camera ports without visiting the site). The 240W PoE budget can power all 6 cameras plus the NVR.

**Why dual-SIM 5G router?**
Indian cellular networks have outages. Dual-SIM with automatic failover (e.g., Jio primary, Airtel backup) ensures the system stays online. 5G provides sufficient bandwidth for uploading violation evidence and remote dashboard access. The industrial temperature rating (-40 to 75 degree C) handles Indian summers inside an outdoor cabinet.

---

### CATEGORY 5: POWER & PROTECTION — INR 75,000

The power system ensures continuous operation through power cuts (common in India) using a three-layer approach: mains power as primary, UPS for short outages, and solar + battery for extended outages.

| # | Item | Model | Specs | Qty | Unit Price (INR) | Total (INR) |
|---|------|-------|-------|-----|-----------------|-------------|
| 21 | Smart UPS | APC Smart-UPS 1500VA (SMT1500I) | 1500VA/1000W, pure sine wave, automatic voltage regulation (AVR), USB/serial monitoring, replaceable battery | 1 | 30,000 | 30,000 |
| 22 | Solar Panel | Luminous 200W Monocrystalline | High-efficiency mono PERC cells, handles Indian heat degradation better than poly | 1 | 10,000 | 10,000 |
| 23 | Solar Charge Controller | Victron SmartSolar MPPT 75/15 | MPPT for 30% better efficiency vs PWM, Bluetooth monitoring via phone | 1 | 8,000 | 8,000 |
| 24 | Battery Bank | Luminous LPTT12150H 150Ah Tall Tubular | Deep cycle, designed for solar, 1500+ cycles, handles Indian temperatures | 1 | 14,000 | 14,000 |
| 25 | Lightning Arrestor | Citel DS60VGPV | Type 2 SPD for solar input + AC mains protection | 1 | 5,000 | 5,000 |
| 26 | MCB + Isolator | Havells 32A DP MCB + isolator | Mains input protection, easy disconnect for maintenance | 1 | 2,000 | 2,000 |
| 27 | Earthing Kit | Copper earthing electrode + wire | Proper earth connection for lightning protection | 1 | 6,000 | 6,000 |
| | | | | | **Subtotal** | **75,000** |

**Power budget calculation:**

| Component | Power Draw |
|-----------|-----------|
| 4x Fixed cameras (PoE) | 60W (15W each) |
| 1x ANPR camera (PoE) | 25W |
| 1x PTZ camera (PoE+) | 60W |
| Jetson AGX Orin (max mode) | 60W |
| PoE Switch | 15W |
| NVR | 20W |
| 5G Router | 12W |
| Cooling fan | 8W |
| **Total** | **260W** |

**Backup duration:**
- UPS alone: 1500VA / 260W = ~3.5 hours (accounting for efficiency losses)
- Solar + battery: 200W panel generates ~800 Wh/day (Indian average). 150Ah x 12V = 1800Wh battery. At 260W draw, battery alone provides ~5 hours. With solar input during daytime, the system can run indefinitely off-grid during daylight hours.
- **Combined: 8+ hours backup through power outages**

---

### CATEGORY 6: MOUNTING & INFRASTRUCTURE — INR 62,000

Professional-grade mounting ensures cameras survive Indian weather (monsoons, dust storms, 50 degree C heat) and vandalism.

| # | Item | Model | Specs | Qty | Unit Price (INR) | Total (INR) |
|---|------|-------|-------|-----|-----------------|-------------|
| 28 | Camera Poles | Hot-dip galvanized steel, 6m octagonal | 150mm base diameter, 75mm top, embedded foundation bolts, corrosion resistant for 15+ years | 2 | 12,000 | 24,000 |
| 29 | Equipment Cabinet | Elbox IP66 Outdoor Cabinet (600x400x250mm) | Double-walled steel, ventilation fans with dust filters, tamper-proof lock, cable glands, internal DIN rail | 1 | 15,000 | 15,000 |
| 30 | PTZ Pole Mount | Heavy-duty corner mount bracket | Stainless steel, rated for 25 kg, with cable pass-through | 1 | 5,000 | 5,000 |
| 31 | Cable Conduit | GI conduit (25mm) + fittings, 50m | Protects cables from rodents, UV, physical damage | 1 | 8,000 | 8,000 |
| 32 | Warning Signage | "CCTV Surveillance Zone" reflective signs | As required by state traffic police regulations, 2 signs per approach road | 8 | 500 | 4,000 |
| 33 | Anti-vandal Hardware | Security torx screws + covers | For all exposed equipment | 1 | 3,000 | 3,000 |
| 34 | Paint & Marking | Road paint for stop line marking | Thermoplastic retro-reflective road marking paint, 4 lanes | 1 | 3,000 | 3,000 |
| | | | | | **Subtotal** | **62,000** |

---

### CATEGORY 7: SOFTWARE & SERVICES — INR 55,000

| # | Item | Description | Duration | Cost (INR) |
|---|------|------------|----------|------------|
| 35 | Plate Recognizer API | Stream Pro plan: unlimited lookups per camera, Indian plate support, 97%+ accuracy | 12 months (₹3,500/month/camera x 1 ANPR camera) | 42,000 |
| 36 | Jio 5G SIM | Primary data SIM, 1.5 GB/day plan | 12 months prepaid | 3,000 |
| 37 | Airtel 4G SIM | Backup data SIM, 1 GB/day plan | 12 months prepaid | 2,500 |
| 38 | Domain + SSL | For remote dashboard access (e.g., traffic.yourdomain.in) | 1 year | 1,500 |
| 39 | AWS S3 Cloud Backup | Offsite backup of violation images (~5 GB/month) | 12 months | 2,000 |
| 40 | Tailscale VPN | Secure remote access to Jetson + NVR | Free tier (up to 100 devices) | 0 |
| | | | **Subtotal** | **51,000** |

---

### CATEGORY 8: INSTALLATION & COMMISSIONING — INR 50,000

| # | Item | Description | Cost (INR) |
|---|------|------------|------------|
| 41 | Civil Works | Foundation for 2 poles, cable trenching, cabinet base | 15,000 |
| 42 | Electrical Installation | Mains connection, earthing, solar panel mounting, UPS wiring | 12,000 |
| 43 | Network Installation | Camera cabling, switch configuration, VLAN setup, 5G router config | 8,000 |
| 44 | Software Deployment | Jetson setup, model optimization with TensorRT, camera calibration | 10,000 |
| 45 | Testing & Commissioning | 3-day on-site testing, threshold tuning, documentation | 5,000 |
| | | **Subtotal** | **50,000** |

---

## TOTAL COST SUMMARY

| Category | Amount (INR) |
|----------|-------------|
| 1. Cameras (6 units) | 2,52,000 |
| 2. Edge Compute (Jetson AGX Orin 64GB) | 3,48,000 |
| 3. Recording & Storage (NVR + NAS) | 98,000 |
| 4. Networking (Switch + 5G Router) | 78,000 |
| 5. Power & Protection (UPS + Solar) | 75,000 |
| 6. Mounting & Infrastructure | 62,000 |
| 7. Software & Services (1 year) | 51,000 |
| 8. Installation & Commissioning | 50,000 |
| | |
| **GRAND TOTAL** | **₹10,14,000** |
| **Contingency buffer** | **-₹14,000 over budget** |

The build comes to approximately ₹10.14L. To bring it under ₹10L exactly, you could drop the Google Coral TPU (₹8,000) and the outdoor display idea, or negotiate volume pricing with the Hikvision distributor (5-10% discount is standard for 6+ camera orders).

**Recurring annual costs:**

| Item | Annual Cost (INR) |
|------|-------------------|
| Plate Recognizer API | 42,000 |
| Cellular data (Jio + Airtel) | 5,500 |
| Cloud backup (AWS S3) | 2,000 |
| Maintenance (lens cleaning, inspections) | 12,000 |
| UPS battery replacement (every 2 years, annualized) | 5,000 |
| **Annual recurring total** | **~₹66,500/year** |

---

## Why Each Component Matters: Decision Rationale

### 8MP vs 4MP Cameras

4MP cameras give you a 2560x1440 image. At a typical Indian intersection where the camera is 6m high and 15m from the stop line, a vehicle number plate occupies roughly 80-120 pixels wide in a 4MP frame. This is borderline for OCR. An 8MP camera (3840x2160) doubles that to 160-240 pixels per plate, which dramatically improves plate recognition accuracy (from ~60% to ~85% read rate). The 8MP ColorVu cameras also produce full-color footage at night, which matters for vehicle color identification in violation reports.

### Dedicated ANPR Camera vs Software-Only ANPR

Our software runs EasyOCR on any camera feed and gets 60-75% plate accuracy. The dedicated Hikvision ANPR camera has hardware-level IR illumination at 850nm that makes reflective Indian plates "glow" while suppressing headlight glare. Combined with the Plate Recognizer API, this pushes accuracy to 95%+ even at night. For a production enforcement system where missed plates mean uncollected fines, this camera pays for itself within months.

### Jetson AGX Orin 64GB: Is It Overkill?

For a single intersection with 6 cameras, yes — the AGX Orin runs at roughly 30% utilization. Here is why it is still the right choice for this budget:

1. **Headroom for better models:** You can run YOLOv8m (medium) instead of YOLOv8n (nano), getting 15-20% better detection accuracy with no framerate issues.
2. **Concurrent model loading:** 64GB RAM lets you load YOLOv8 + a dedicated helmet detection model (trained on Roboflow) + EasyOCR + the plate detection pipeline all simultaneously, with no model swapping.
3. **Future scaling:** When you add a second intersection, the same AGX Orin can handle 12+ camera feeds without buying another compute device.
4. **TensorRT INT8:** Convert all models to INT8 precision for 3-5x speedup. The AGX Orin's 64 Tensor cores are specifically designed for this.

**If you want to save ₹2,35,000:** Replace with the Jetson Orin NX 16GB (₹85,000). It comfortably handles 4-6 cameras with YOLOv8s and is the sweet spot for a single intersection. Reallocate the savings to more cameras, a larger NAS, or a second intersection.

---

## Detailed Implementation Plan

### Phase 1: Procurement & Software Prep (Week 1-3)

**Week 1: Order Hardware**

Order from these sources (verified Indian availability):

| Component | Source | Delivery Time |
|-----------|--------|--------------|
| Jetson AGX Orin 64GB | ThinkRobotics.com or Robu.in | 5-7 days |
| Samsung 990 PRO 2TB | Amazon India | 1-2 days |
| Google Coral USB | Robu.in or ThinkRobotics.com | 5-7 days |
| Hikvision cameras (all) | Local authorized distributor (find at hikvision.com/in/en/where-to-buy) | 3-5 days |
| Hikvision NVR | Same distributor as cameras | 3-5 days |
| WD Purple Pro 8TB x2 | Amazon India or local IT distributor | 1-3 days |
| Synology DS224+ + HDDs | Amazon India or PrimeABGB.com | 3-5 days |
| Hikvision PoE Switch | Hikvision distributor | 3-5 days |
| Teltonika RUTX50 | Amazon India or Iconic IT Store | 7-10 days |
| APC Smart-UPS 1500VA | Amazon India or local UPS dealer | 2-3 days |
| Solar panel + controller + battery | Luminous dealer or Amazon India | 3-5 days |
| Cables, conduit, enclosure | Local electrical supplier (Rathi/Polycab dealer) | 1-2 days |
| Poles, brackets, civil material | Local fabricator + hardware store | 7-10 days |

**Week 1-2: Software Development & Testing (Parallel)**

While hardware ships, prepare the software:

```bash
# 1. Set up development machine
cd traffic_management_system
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# 2. Copy .env.example to .env
cp .env.example .env

# 3. Download sample Indian traffic video
python download_sample_video.py

# 4. Test CLI processing
python main.py --process sample_data/indian_traffic_sample.mp4

# 5. Start dashboard and test web UI
python main.py
# Open http://localhost:8000

# 6. If you have an NVIDIA GPU on your dev machine:
# Edit .env: YOLO_DEVICE=cuda
# This tests GPU acceleration before deploying to Jetson
```

**Week 2-3: Train Custom Helmet Detection Model**

The built-in helmet detector uses heuristic head-region analysis. For production accuracy, train a custom YOLO model:

1. Go to https://universe.roboflow.com and search "helmet detection india"
2. Find a dataset with 5000+ images of Indian two-wheeler riders
3. Export in YOLOv8 format
4. Train:
```bash
from ultralytics import YOLO
model = YOLO('yolov8m.pt')
model.train(data='helmet_dataset/data.yaml', epochs=100, imgsz=640, device='cuda')
```
5. Replace the heuristic detector with this trained model in `detectors/helmet_detector.py`

### Phase 2: Site Survey & Civil Works (Week 3-4)

**Day 1: Site Survey Checklist**

Visit the intersection with a measuring tape, phone (for photos), and notebook:

| Check | What to Record | Why |
|-------|---------------|-----|
| Intersection geometry | Number of lanes per approach, road width, median presence | Determines number and placement of cameras |
| Existing infrastructure | Traffic light poles, electricity poles, nearby buildings | Potential mounting points (avoid installing new poles if possible) |
| Power source | Nearest electricity connection, distance to pole | Determines cable length, whether solar is primary or backup |
| Cellular signal | 4G/5G signal strength at the site (use Network Cell Info app) | Validates 5G router feasibility |
| Traffic pattern | Peak hours, vehicle mix (% two-wheelers, cars, buses) | Calibrates detection thresholds |
| Stop line position | Distance from traffic light to stop line | Critical for red light violation zone configuration |
| Sun position | Direction of sunrise/sunset relative to cameras | Avoid pointing cameras directly into the sun |
| Vandalism risk | How exposed the equipment will be, foot traffic | Determines cabinet lock type, pole height |

**Day 2-3: Camera Angle Planning**

For each camera position, calculate:

```
Optimal camera height: 5-6 meters
Tilt angle: 15-25 degrees downward
Horizontal angle: perpendicular to traffic flow (±15 degrees)

For ANPR camera specifically:
- Distance from plate: 8-15 meters
- Angle to plate: <30 degrees from perpendicular
- Height: 1.5-3 meters (lower than other cameras, closer to plate height)
```

**Day 4-7: Civil Works**

1. Pour concrete foundations for 2 poles (48-hour curing time)
2. Dig cable trenches (30 cm deep, from poles to cabinet location)
3. Install GI conduit in trenches
4. Mount equipment cabinet on wall or pole base
5. Install earthing electrode (3m copper rod, poured with charcoal + salt for Indian soil conductivity)

### Phase 3: Installation (Week 4-5)

**Day 1: Pole & Camera Installation**

```
Step 1: Erect galvanized poles using crane/manual labor
Step 2: Mount fixed cameras (4 units) - one per approach road
Step 3: Mount PTZ camera on highest point (6m) for overview
Step 4: Mount ANPR camera at lower height (2-3m) facing primary approach
Step 5: Aim all cameras roughly (fine-tuning done after cabling)
```

**Day 2: Cabling**

```
Step 1: Run Cat6A from each camera to equipment cabinet through conduit
Step 2: Terminate all cables with RJ45 connectors (test each with cable tester)
Step 3: Install surge protectors at both ends of each cable run
Step 4: Run power cable from mains to cabinet
Step 5: Mount solar panel on cabinet roof or adjacent pole
```

**Day 3: Equipment Cabinet Setup**

```
Cabinet Layout (inside, top to bottom):
┌─────────────────────────────┐
│  [Cooling Fan + Filter]     │  ← Top: exhaust fan with dust filter
│                             │
│  [Jetson AGX Orin]          │  ← DIN rail mounted, oriented for airflow
│  [Google Coral USB]         │
│                             │
│  [PoE Switch - 16 port]    │  ← All camera cables terminate here
│                             │
│  [NVR + 2x 8TB HDD]        │  ← Vibration-dampened shelf
│                             │
│  [5G Router]                │  ← External antenna connectors through cabinet wall
│  [Solar Controller]        │
│                             │
│  [APC Smart-UPS 1500VA]    │  ← Bottom: heaviest component
│  [Battery Bank]             │
│                             │
│  [MCB + Isolator + Earth]   │  ← Mains input protection
└─────────────────────────────┘

Cable Management:
- Camera PoE cables enter from top via weatherproof glands
- Power cables enter from bottom
- All internal cables zip-tied to DIN rail
- 50mm gap between UPS and Jetson for airflow
```

**Day 4: Jetson AGX Orin Software Deployment**

```bash
# Flash Jetson with JetPack 6.0 (latest)
# Connect monitor + keyboard for initial setup, or SSH after flashing

# 1. System setup
sudo apt update && sudo apt upgrade -y
sudo apt install python3-pip python3-venv libopencv-dev git -y

# 2. Install CUDA + TensorRT (included in JetPack)
# Verify:
python3 -c "import torch; print(torch.cuda.is_available())"  # Should print True

# 3. Copy project
scp -r traffic_management_system/ jetson@<ip>:~/

# 4. Setup Python environment
cd ~/traffic_management_system
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 5. Configure for production
cat > .env << 'EOF'
DATABASE_URL=sqlite+aiosqlite:///./traffic_violations.db
YOLO_MODEL=yolov8m.pt
YOLO_DEVICE=cuda
CONFIDENCE_THRESHOLD=0.5
HELMET_CONFIDENCE=0.45
FRAME_SKIP=1
PLATE_RECOGNIZER_API_KEY=your_actual_key_here
PLATE_RECOGNIZER_REGION=in
HOST=0.0.0.0
PORT=8000
DEBUG=false
LOG_LEVEL=INFO
EOF

# 6. Optimize YOLO model with TensorRT for maximum speed
python3 -c "
from ultralytics import YOLO
model = YOLO('yolov8m.pt')
model.export(format='engine', device=0, half=True)  # Creates yolov8m.engine
print('TensorRT optimization complete!')
"

# 7. Test with a sample video from the cameras
python main.py --process test_clip.mp4

# 8. Start the server
python main.py
```

**Day 5: Camera Calibration**

This is the most critical step. Open the dashboard at `http://<jetson-ip>:8000`:

1. **Record a 1-minute test clip** from each camera
2. **Upload to dashboard** and take a screenshot of one frame
3. **Measure pixel coordinates** using any image editor (GIMP, Paint):
   - Traffic light ROI: the rectangle around the traffic light (x1, y1, x2, y2)
   - Stop line Y: the Y coordinate of the painted stop line
   - Lane boundaries: left and right X coordinates per lane
4. **Enter coordinates** in the dashboard Configuration tab
5. **Process the test clip** and verify detections visually
6. **Adjust thresholds** if needed:
   - Too many false positives → increase confidence threshold
   - Missing violations → decrease confidence threshold
   - Red light not detected → adjust HSV ranges for your specific traffic light

### Phase 4: Testing & Go-Live (Week 5-6)

**Day 1-3: Accuracy Testing**

Record and process footage at different conditions:

| Condition | When to Test | What to Verify |
|-----------|-------------|---------------|
| Morning rush | 8:00-10:00 AM | Heavy traffic, sunlight from east |
| Afternoon | 12:00-2:00 PM | Harsh overhead sun, max WDR test |
| Evening rush | 5:00-7:00 PM | Sunset glare, transition to night |
| Night | 9:00-11:00 PM | IR/ColorVu performance, plate reading under artificial light |
| Rain | During monsoon | Lens clarity, visibility through rain |
| Fog | Winter morning | Reduced visibility, false positive check |

**Day 4: Systemd Service Setup**

```ini
# /etc/systemd/system/traffic-ai.service
[Unit]
Description=Intelligent Traffic Management System
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=jetson
Group=jetson
WorkingDirectory=/home/jetson/traffic_management_system
Environment=PATH=/home/jetson/traffic_management_system/venv/bin:/usr/local/bin:/usr/bin
ExecStart=/home/jetson/traffic_management_system/venv/bin/python main.py
Restart=always
RestartSec=15
StandardOutput=journal
StandardError=journal
# Ensure GPU is available
ExecStartPre=/bin/sleep 10

# Watchdog: restart if unresponsive for 60s
WatchdogSec=60

[Install]
WantedBy=multi-user.target
```

```bash
# Enable and start
sudo systemctl daemon-reload
sudo systemctl enable traffic-ai.service
sudo systemctl start traffic-ai.service

# Check status
sudo systemctl status traffic-ai.service
journalctl -u traffic-ai.service -f  # Follow logs
```

**Day 5: Remote Access Setup (Tailscale VPN)**

```bash
# On Jetson
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up

# On your laptop/phone
# Install Tailscale app and join the same network
# Access dashboard at: http://<jetson-tailscale-ip>:8000
# SSH: ssh jetson@<jetson-tailscale-ip>
```

**Day 6-7: Go-Live Checklist**

- [ ] All 6 cameras producing clear images (day and night verified)
- [ ] NVR recording all 6 channels continuously
- [ ] Red light detection correctly identifies signal state
- [ ] Stop line crossing triggers violation during red light
- [ ] Helmet detection working on two-wheelers
- [ ] Triple riding detection counting riders correctly
- [ ] ANPR reading plates at >80% accuracy
- [ ] Violations appearing in dashboard with images
- [ ] Plate Recognizer API connected and returning results
- [ ] UPS tested: unplugged mains, system stayed online
- [ ] Solar charging verified: battery charging during daytime
- [ ] 5G connectivity stable, dashboard accessible remotely
- [ ] Automatic restart working: `sudo reboot` → system comes back up
- [ ] Logs rotating correctly, disk space monitored
- [ ] Warning signage installed at all approaches

---

## Scaling: Adding a Second Intersection

With the Jetson AGX Orin 64GB, you have enough compute headroom to handle a second intersection's cameras. The expansion plan:

1. **Install 4-6 cameras** at the new intersection (₹2-3L)
2. **Run fiber or point-to-point wireless** from new intersection to the Jetson cabinet (₹30-50K)
3. **Add cameras to the existing PoE switch** (or add a second switch at the new site)
4. **No additional compute needed** — the AGX Orin handles 12+ streams
5. **Switch database to PostgreSQL** for better concurrent access:
   ```
   DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/traffic_db
   ```

For 3+ intersections, deploy a Jetson at each intersection and aggregate to a central PostgreSQL server.

---

## Maintenance Schedule (Annual)

| Task | Frequency | Estimated Cost/Year | Who Does It |
|------|-----------|-------------------|-------------|
| Camera lens cleaning | Monthly | ₹6,000 (technician visits) | Trained technician |
| Cable inspection | Quarterly | Included in technician visits | Technician |
| Software updates | Monthly | ₹0 (remote via SSH) | Developer |
| AI model retraining | Every 6 months | ₹0-10,000 (if outsourced) | ML engineer |
| UPS battery check | Every 6 months | ₹0 (visual inspection) | Technician |
| UPS battery replacement | Every 2 years | ₹10,000 | Technician |
| HDD health check | Monthly | ₹0 (automated SMART monitoring) | Automated |
| HDD replacement (NVR) | Every 3-4 years | ₹36,000 | Technician |
| Solar panel cleaning | Quarterly | ₹2,000 | Technician |
| Full system backup | Daily (automated) | ₹2,000/year (cloud) | Automated |
| False positive review | Weekly | ₹0 (done by traffic operator) | Traffic police |

**Estimated annual maintenance cost: ₹66,500** (including software services)

---

## Legal Compliance (India)

| Requirement | Regulation | Action Needed |
|-------------|-----------|--------------|
| Authorization for CCTV surveillance | State Traffic Police Standing Order | Obtain written permission from District SP/Commissioner |
| Data protection | IT Act 2000, Section 43A + DPDP Act 2023 | Implement data retention policy (delete non-violation footage after 30 days) |
| Public notice of surveillance | Various state CCTV policies | Install warning signage at all approaches (included in BOM) |
| Evidence admissibility | Indian Evidence Act, Section 65B | Ensure NVR timestamps are accurate; maintain chain of custody for violation images |
| Number plate data handling | DPDP Act 2023 | Plate data is personal data; encrypt at rest, restrict access to authorized personnel |
| Challan issuance | Motor Vehicles Act 2019, Section 136 | Electronic evidence from cameras is admissible for automatic challan generation |

---

## Procurement Sources (India)

| Category | Recommended Source | Alternative |
|----------|-------------------|-------------|
| NVIDIA Jetson | ThinkRobotics.com, Robu.in | Amazon India, Tanna TechBiz |
| Hikvision Cameras | Authorized distributor (hikvision.com/in/where-to-buy) | IndiaMart verified sellers |
| NVR + Storage | Same Hikvision distributor | PrimeABGB, MD Computers |
| Synology NAS | Amazon India, PrimeABGB | Flipkart, IT depot |
| Networking (Teltonika) | Amazon India, Iconic IT Store | IndiaMart |
| UPS (APC) | Amazon India, local APC dealer | Flipkart, Moglix |
| Solar (Luminous) | Luminous authorized dealer | Amazon India, IndiaMart |
| Cables (Polycab/Finolex) | Local electrical wholesale market | IndiaMart, Moglix |
| Poles + Fabrication | Local steel fabricator | IndiaMart (search "camera pole manufacturer") |
| Installation | Local CCTV installer (verify experience with AI/IP systems) | SecurityKart, Zicom |
