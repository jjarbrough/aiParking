# AI Parking System - Design Document

**Version:** 1.0  
**Date:** 2024  
**Platform:** Raspberry Pi 4/5 with Raspberry Pi OS

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Architecture](#architecture)
3. [System Components](#system-components)
4. [Data Flow](#data-flow)
5. [Technical Specifications](#technical-specifications)
6. [Design Decisions](#design-decisions)
7. [API and Interfaces](#api-and-interfaces)
8. [Dependencies](#dependencies)
9. [Performance Considerations](#performance-considerations)
10. [Security Considerations](#security-considerations)
11. [Future Enhancements](#future-enhancements)

---

## System Overview

### Purpose
The AI Parking System is an intelligent parking space monitoring solution that uses computer vision and machine learning to detect vehicles in parking spaces and provide real-time availability status through a web interface.

### Key Features
- **Automated Image Capture**: Captures parking lot images at regular intervals (15 seconds)
- **Vehicle Detection**: Uses YOLOv8 deep learning model to detect vehicles (cars, motorcycles, buses, trucks)
- **Space Analysis**: Automatically divides parking areas into spaces and determines occupancy
- **Visual Marking**: Marks spaces with green checkmarks (empty) or red X's (occupied)
- **Web Interface**: Real-time web dashboard showing parking space status
- **Auto-refresh**: Web interface updates every 15 seconds automatically

### Target Hardware
- **Primary Platform**: Raspberry Pi 4 or Raspberry Pi 5
- **Camera**: Raspberry Pi Camera Module (compatible with both legacy and modern interfaces)
- **OS**: Raspberry Pi OS (Bookworm or newer recommended)

---

## Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Raspberry Pi System                       │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────┐         ┌──────────────┐                │
│  │   Camera     │─────────▶│ pictures.py  │                │
│  │   Module     │          │              │                │
│  └──────────────┘          └──────┬───────┘                │
│                                    │                         │
│                                    ▼                         │
│                          ┌─────────────────┐                │
│                          │  Image Pipeline  │                │
│                          └────────┬─────────┘                │
│                                   │                          │
│                    ┌──────────────┼──────────────┐          │
│                    ▼              ▼              ▼          │
│            ┌──────────────┐ ┌──────────────┐ ┌──────────┐ │
│            │carDetection.py│ │ marking.py   │ │frontend.py│ │
│            │               │ │              │ │          │ │
│            │ YOLOv8 Model │ │ Space Logic  │ │ Flask    │ │
│            │ Detection     │ │ Marking      │ │ Web UI   │ │
│            └───────────────┘ └──────────────┘ └──────────┘ │
│                                                               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │  pictures/   │  │marked_spaces/ │  │detected_cars/ │    │
│  │  (raw)       │  │ (processed)   │  │ (annotated)  │    │
│  └──────────────┘  └──────────────┘  └──────────────┘    │
│                                                               │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │  Web Browser    │
                    │  (Client)       │
                    └─────────────────┘
```

### System Layers

1. **Hardware Layer**: Camera module, Raspberry Pi hardware
2. **Capture Layer**: `pictures.py` - Image acquisition
3. **Processing Layer**: `carDetection.py`, `marking.py` - AI processing
4. **Presentation Layer**: `frontend.py` - Web interface
5. **Storage Layer**: File system (images, processed results)

---

## System Components

### 1. pictures.py - Image Capture Module

**Purpose**: Captures images from the camera at regular intervals and initiates processing pipeline.

**Key Functions**:
- `take_picture_picamera2()`: Modern camera interface (picamera2)
- `take_picture_picamera()`: Legacy camera interface (picamera)

**Features**:
- Automatic camera interface detection (supports both old and new Pi OS)
- Timestamped image filenames
- Automatic pipeline integration
- 15-second capture interval
- Graceful error handling

**Output**: 
- Raw images saved to `pictures/` directory
- Format: `image_YYYYMMDD_HHMMSS.jpg`

### 2. carDetection.py - Vehicle Detection Module

**Purpose**: Detects vehicles in images using deep learning.

**Key Functions**:
- `get_shared_model()`: Loads and caches YOLO model (singleton pattern)
- `detect_cars_yolo_from_image()`: Detects vehicles in numpy array image
- `detect_cars_yolo()`: Detects vehicles from image file path
- `detect_cars_opencv_dnn()`: Fallback detection using OpenCV DNN

**Detection Model**:
- **Primary**: YOLOv8 Nano (`yolov8n.pt`)
  - Lightweight model optimized for Raspberry Pi
  - ~6MB model file
  - Fast inference (~1-3 seconds per image on Pi 4)
  
- **Vehicle Classes Detected**:
  - Car (COCO class 2)
  - Motorcycle (COCO class 3)
  - Bus (COCO class 5)
  - Truck (COCO class 7)

**Output**:
- Bounding box coordinates: `[(x1, y1, x2, y2), ...]`
- Annotated images saved to `detected_cars/` directory

### 3. marking.py - Parking Space Analysis Module

**Purpose**: Divides parking area into spaces and marks occupancy status.

**Key Functions**:
- `divide_into_spaces()`: Divides image into parking spaces
  - Auto-detection: Uses edge detection to find parking lines
  - Manual: Divides into specified number of equal spaces
- `detect_parking_lines()`: Detects vertical parking lines using Canny edge detection and Hough transform
- `check_space_occupied()`: Determines if a space contains a vehicle
  - Uses overlap threshold (30% default)
  - Checks if car center is within space bounds
- `draw_mark()`: Draws visual markers (✓ for empty, ✗ for occupied)
- `mark_parking_spaces()`: Main processing function
- `process_image_pipeline()`: Full pipeline integration

**Space Detection Algorithm**:
1. Convert image to grayscale
2. Apply Gaussian blur
3. Canny edge detection
4. Hough line transform (vertical lines)
5. Filter and group lines
6. Create space boundaries

**Output**:
- Marked images saved to `marked_spaces/` directory
- Visual indicators: Green ✓ (empty), Red ✗ (occupied)
- Space boundaries drawn as gray lines
- Summary text overlay

### 4. frontend.py - Web Interface Module

**Purpose**: Provides real-time web dashboard for parking space status.

**Technology Stack**:
- **Framework**: Flask (Python web framework)
- **Frontend**: HTML5, CSS3, JavaScript (vanilla)
- **Communication**: RESTful API (JSON)

**Key Functions**:
- `load_model()`: Loads YOLO model for real-time analysis
- `get_latest_image()`: Retrieves most recent captured image
- `analyze_parking_spaces()`: Analyzes image and returns space status
- `get_status()`: API endpoint returning JSON status

**API Endpoints**:
- `GET /`: Main dashboard page
- `GET /api/status`: JSON API for parking space status

**Response Format**:
```json
{
  "spaces": [
    {"occupied": true, "space_number": 1},
    {"occupied": false, "space_number": 2},
    ...
  ],
  "total_spaces": 5,
  "occupied": 2,
  "empty": 3,
  "cars_detected": 2,
  "image": "image_20240101_120000.jpg",
  "timestamp": "2024-01-01T12:00:00"
}
```

**UI Features**:
- Real-time statistics (Total, Occupied, Available)
- Visual space indicators (✓/✗)
- Auto-refresh every 15 seconds
- Manual refresh button
- Responsive design
- Modern gradient styling

---

## Data Flow

### Image Processing Pipeline

```
1. Camera Capture (pictures.py)
   │
   ├─▶ Save raw image → pictures/image_TIMESTAMP.jpg
   │
   └─▶ Trigger Pipeline
       │
       ├─▶ Vehicle Detection (carDetection.py)
       │   │
       │   ├─▶ Load YOLO Model (cached)
       │   ├─▶ Run Inference
       │   └─▶ Extract Bounding Boxes
       │       │
       │       └─▶ Return: [(x1, y1, x2, y2), ...]
       │
       └─▶ Space Analysis (marking.py)
           │
           ├─▶ Divide Image into Spaces
           │   ├─▶ Auto-detect lines OR
           │   └─▶ Equal division
           │
           ├─▶ Check Each Space
           │   ├─▶ Calculate overlap with car boxes
           │   └─▶ Determine occupancy
           │
           └─▶ Mark and Save
               ├─▶ Draw markers (✓/✗)
               ├─▶ Draw boundaries
               └─▶ Save → marked_spaces/marked_IMAGE.jpg
```

### Web Interface Flow

```
1. Client Request
   │
   ├─▶ GET / → Render HTML Dashboard
   │
   └─▶ GET /api/status → JSON Response
       │
       ├─▶ Get Latest Image (pictures/)
       ├─▶ Load YOLO Model (if needed)
       ├─▶ Detect Vehicles
       ├─▶ Divide into Spaces
       ├─▶ Check Occupancy
       └─▶ Return JSON
```

---

## Technical Specifications

### Performance Metrics

| Metric | Target | Notes |
|--------|--------|-------|
| Image Capture Interval | 15 seconds | Configurable in code |
| Detection Time | 1-3 seconds | Per image on Pi 4 |
| Model Size | ~6 MB | YOLOv8 Nano |
| Memory Usage | ~200-400 MB | During processing |
| Web Response Time | < 2 seconds | Including detection |
| Image Resolution | 1920x1080 | Default (configurable) |

### File Structure

```
aiParking/
├── pictures.py              # Camera capture module
├── carDetection.py          # Vehicle detection module
├── marking.py               # Space marking module
├── frontend.py              # Web interface module
├── test_ai_parking.py       # Test suite
├── requirements.txt         # Python dependencies
├── SETUP_GUIDE.md           # Setup instructions
├── DESIGN_DOCUMENT.md        # This document
│
├── pictures/                # Raw captured images
│   └── image_*.jpg
│
├── marked_spaces/           # Processed images with markers
│   └── marked_*.jpg
│
└── detected_cars/           # Detection results (optional)
    └── detected_*.jpg
```

### Image Formats
- **Input**: JPEG from camera
- **Processing**: NumPy arrays (BGR format via OpenCV)
- **Output**: JPEG files

### Model Specifications
- **Framework**: Ultralytics YOLOv8
- **Model**: YOLOv8 Nano (yolov8n.pt)
- **Input Size**: 640x640 (automatically resized)
- **Classes**: 80 COCO classes (filtered to vehicles)
- **Confidence Threshold**: Default (model-dependent)

---

## Design Decisions

### 1. YOLOv8 Nano Model Selection
**Decision**: Use YOLOv8 Nano instead of larger models (Small, Medium, Large)

**Rationale**:
- Raspberry Pi has limited computational resources
- Nano model provides good accuracy with fast inference
- Model size is small (~6MB), quick to download
- Balances accuracy and performance

**Trade-offs**:
- Slightly lower accuracy than larger models
- May miss very small or distant vehicles
- Acceptable for parking lot monitoring use case

### 2. 15-Second Capture Interval
**Decision**: Capture images every 15 seconds

**Rationale**:
- Balances real-time monitoring with system load
- Prevents excessive storage usage
- Allows sufficient time for processing between captures
- Parking spaces don't change frequently

**Trade-offs**:
- Not truly "real-time" (15-second delay)
- May miss very quick parking/unparking events
- Acceptable for most use cases

### 3. Dual Camera Interface Support
**Decision**: Support both picamera2 (new) and picamera (legacy)

**Rationale**:
- Raspberry Pi OS versions vary
- Ensures compatibility across different Pi models
- Automatic detection and fallback
- Future-proof design

### 4. Space Detection Strategy
**Decision**: Auto-detect lines with fallback to equal division

**Rationale**:
- Flexible for different parking lot layouts
- Works even without visible lines
- User can override with manual space count
- Robust error handling

### 5. Shared Model Caching
**Decision**: Singleton pattern for YOLO model

**Rationale**:
- Model loading is expensive (~2-5 seconds)
- Multiple modules need the same model
- Reduces memory usage
- Improves performance significantly

### 6. UTF-8 Encoding Configuration
**Decision**: Explicit UTF-8 encoding for all I/O

**Rationale**:
- Prevents Unicode errors with emojis in logs
- Ensures compatibility across systems
- Handles international characters
- Required for ultralytics library compatibility

### 7. File-Based Storage
**Decision**: Store images in filesystem directories

**Rationale**:
- Simple and reliable
- Easy to debug and inspect
- No database overhead
- Works well for small-scale deployments

**Trade-offs**:
- No historical data querying
- Storage grows over time
- Manual cleanup may be needed
- Not suitable for very large deployments

---

## API and Interfaces

### Module Interfaces

#### carDetection Module
```python
# Model Management
get_shared_model() -> YOLO model or None

# Detection Functions
detect_cars_yolo_from_image(image: np.ndarray, model) -> List[Tuple[int, int, int, int]]
detect_cars_yolo(image_path: Path, model, save_annotated: bool) -> Tuple[int, np.ndarray]

# Constants
VEHICLE_CLASSES: List[int] = [2, 3, 5, 7]
YOLO_AVAILABLE: bool
```

#### marking Module
```python
# Space Division
divide_into_spaces(image: np.ndarray, num_spaces: Optional[int]) -> List[Tuple[int, int]]
detect_parking_lines(image: np.ndarray) -> List[int]

# Occupancy Detection
check_space_occupied(space_x1: int, space_x2: int, car_boxes: List, threshold: float) -> bool

# Visualization
draw_mark(image: np.ndarray, x: int, y: int, mark_type: str, size: int) -> None

# Main Functions
mark_parking_spaces(image_path: Path, num_spaces: Optional[int], 
                   output_path: Optional[Path], model) -> np.ndarray
process_image_pipeline(image_path: Path, num_spaces: Optional[int]) -> Optional[str]
```

#### frontend Module
```python
# Model Management
load_model() -> YOLO model or None

# Image Processing
get_latest_image() -> Optional[Path]
analyze_parking_spaces(image_path: Path, num_spaces: Optional[int]) -> Tuple[List[bool], int]

# Flask Routes
@app.route('/') -> HTML
@app.route('/api/status') -> JSON
```

### Web API

#### GET /api/status
Returns current parking space status.

**Response**:
```json
{
  "spaces": [
    {"occupied": true, "space_number": 1},
    {"occupied": false, "space_number": 2}
  ],
  "total_spaces": 5,
  "occupied": 2,
  "empty": 3,
  "cars_detected": 2,
  "image": "image_20240101_120000.jpg",
  "timestamp": "2024-01-01T12:00:00"
}
```

**Error Response**:
```json
{
  "error": "Error message",
  "spaces": []
}
```

---

## Dependencies

### System Dependencies
- **Raspberry Pi OS**: Bookworm or newer (recommended)
- **Python**: 3.7 or higher
- **Camera**: Raspberry Pi Camera Module
- **RAM**: Minimum 2GB (4GB recommended)

### Python Packages

| Package | Version | Purpose |
|---------|---------|---------|
| opencv-python | >=4.5.0 | Image processing, computer vision |
| ultralytics | >=8.0.0 | YOLOv8 model framework |
| numpy | >=1.19.0,<2.0.0 | Numerical operations |
| flask | >=2.0.0 | Web framework |
| picamera2 | System | Camera interface (via apt) |

### Optional Dependencies
- **simplejpeg**: Used by picamera2 (installed automatically)
- **Pillow**: Image handling (may be required by dependencies)

### Installation Notes
- NumPy must be installed before simplejpeg to avoid binary incompatibility
- YOLO model downloads automatically on first use (~6MB)
- OpenCV may take 10-20 minutes to compile on Raspberry Pi

---

## Performance Considerations

### Optimization Strategies

1. **Model Caching**: YOLO model loaded once and reused
2. **Image Resolution**: Default 1920x1080 (can be reduced for faster processing)
3. **Processing Interval**: 15 seconds allows time for processing
4. **Lazy Loading**: Model only loaded when needed
5. **Error Handling**: Graceful degradation if components fail

### Bottlenecks

1. **YOLO Inference**: Primary bottleneck (~1-3 seconds)
   - Mitigation: Use Nano model, consider GPU acceleration (future)
   
2. **Image I/O**: Reading/writing images
   - Mitigation: Use fast storage (SD card class 10+)
   
3. **Web Interface**: Real-time analysis on request
   - Mitigation: Cache results, reduce update frequency

### Scalability

**Current Design**: Suitable for single parking lot monitoring

**Limitations**:
- File-based storage doesn't scale well
- Single-threaded processing
- No distributed processing

**Future Scalability Options**:
- Database for historical data
- Multi-threaded processing
- Multiple camera support
- Cloud-based processing

---

## Security Considerations

### Current Security Status

**⚠️ Not Production-Ready for Public Networks**

1. **No Authentication**: Web interface is open to anyone on network
2. **No Encryption**: HTTP only (no HTTPS)
3. **No Access Control**: No user management
4. **File System**: Images stored without encryption

### Recommendations for Production

1. **Network Security**:
   - Use firewall (ufw) to restrict access
   - Run on private network only
   - Consider VPN for remote access

2. **Web Security**:
   - Add authentication (Flask-Login)
   - Enable HTTPS (Let's Encrypt)
   - Implement rate limiting

3. **Data Security**:
   - Encrypt stored images
   - Implement data retention policies
   - Secure camera access

4. **System Security**:
   - Keep system updated
   - Use strong passwords
   - Disable unnecessary services

---

## Future Enhancements

### Short-Term Improvements

1. **Configuration File**: YAML/JSON config for settings
   - Capture interval
   - Number of spaces
   - Model selection
   - Image resolution

2. **Historical Data**: Database integration
   - SQLite for local storage
   - Track occupancy over time
   - Generate reports

3. **Notifications**: Alert system
   - Email/SMS when spaces full
   - Webhook integration
   - Push notifications

4. **Multi-Camera Support**: Multiple parking areas
   - Camera selection
   - Separate space tracking
   - Unified dashboard

### Medium-Term Enhancements

1. **Machine Learning Improvements**:
   - Fine-tune model on parking lot data
   - Better space detection
   - Vehicle type classification

2. **Mobile App**: Native mobile interface
   - Real-time updates
   - Push notifications
   - Offline capability

3. **Analytics Dashboard**: Advanced reporting
   - Occupancy trends
   - Peak time analysis
   - Utilization statistics

4. **Integration**: Third-party systems
   - Parking payment systems
   - Building management systems
   - IoT platforms

### Long-Term Vision

1. **Cloud Integration**: Centralized monitoring
   - Multiple locations
   - Central dashboard
   - Cloud-based processing

2. **AI Enhancements**:
   - Predictive occupancy
   - Anomaly detection
   - License plate recognition (privacy-compliant)

3. **Edge Computing**: Optimized for edge devices
   - Model quantization
   - Hardware acceleration (GPU/TPU)
   - Reduced latency

4. **Enterprise Features**:
   - Multi-tenant support
   - Role-based access control
   - Audit logging
   - Compliance features

---

## Conclusion

The AI Parking System provides a cost-effective, intelligent solution for parking space monitoring using readily available hardware (Raspberry Pi) and open-source software. The modular design allows for easy maintenance and future enhancements, while the use of modern deep learning models ensures accurate vehicle detection.

The system is designed to be:
- **Accessible**: Uses affordable hardware
- **Modular**: Easy to understand and modify
- **Extensible**: Ready for future enhancements
- **Reliable**: Graceful error handling and fallbacks

For questions or contributions, refer to the codebase and setup guide.

---

**Document Version**: 1.0  
**Last Updated**: 2024  
**Maintainer**: AI Parking System Development Team

