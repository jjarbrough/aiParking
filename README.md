# AI Parking System

An intelligent parking space monitoring system using computer vision and machine learning, designed for Raspberry Pi.

## 🚗 Features

- **Automated Image Capture**: Captures parking lot images at regular intervals (15 seconds)
- **Vehicle Detection**: Uses YOLOv8 deep learning model to detect vehicles (cars, motorcycles, buses, trucks)
- **Space Analysis**: Automatically divides parking areas into spaces and determines occupancy
- **Visual Marking**: Marks spaces with green checkmarks (empty) or red X's (occupied)
- **Web Interface**: Real-time web dashboard showing parking space status
- **Auto-refresh**: Web interface updates every 15 seconds automatically

## 📋 Requirements

- Raspberry Pi 4 or Raspberry Pi 5
- Raspberry Pi Camera Module
- Raspberry Pi OS (Bookworm or newer recommended)
- Python 3.7+

## 🚀 Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/aiParking.git
   cd aiParking
   ```

2. **Install dependencies:**
   ```bash
   sudo apt update
   sudo apt install -y python3-pip python3-picamera2 python3-numpy python3-dev
   
   # Fix numpy compatibility
   pip3 install --break-system-packages --force-reinstall --no-cache-dir numpy
   pip3 install --break-system-packages --force-reinstall --no-cache-dir simplejpeg
   
   # Install Python packages
   pip3 install --break-system-packages -r requirements.txt
   ```

3. **Enable camera:**
   ```bash
   sudo raspi-config
   # Navigate to: Interface Options → Camera → Enable
   ```

4. **Run the system:**
   
   **Terminal 1 - Camera and Processing:**
   ```bash
   python3 pictures.py
   ```
   
   **Terminal 2 - Web Interface:**
   ```bash
   python3 frontend.py
   ```
   
5. **Access the web interface:**
   - On Raspberry Pi: `http://localhost:5000`
   - From another device: `http://[RASPBERRY_PI_IP]:5000`

## 📁 Project Structure

```
aiParking/
├── pictures.py              # Camera capture module
├── carDetection.py          # Vehicle detection module
├── marking.py               # Space marking module
├── frontend.py              # Web interface module
├── test_ai_parking.py       # Test suite
├── requirements.txt         # Python dependencies
├── SETUP_GUIDE.md           # Detailed setup instructions
├── DESIGN_DOCUMENT.md       # Technical design documentation
└── README.md                # This file
```

## 🧪 Testing

Run the test suite:
```bash
python3 test_ai_parking.py
```

## 📚 Documentation

- [Setup Guide](SETUP_GUIDE.md) - Detailed installation and configuration instructions
- [Design Document](DESIGN_DOCUMENT.md) - Technical architecture and design decisions

## 🛠️ Technology Stack

- **Computer Vision**: OpenCV, YOLOv8 (Ultralytics)
- **Web Framework**: Flask
- **Image Processing**: NumPy, OpenCV
- **Camera Interface**: picamera2 (modern) / picamera (legacy)

## 📝 License

This project is open source and available for educational and personal use.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## ⚠️ Notes

- First run will download the YOLOv8 model (~6MB)
- Processing time: ~1-3 seconds per image on Raspberry Pi 4
- Images are stored locally in `pictures/`, `marked_spaces/`, and `detected_cars/` directories

## 📧 Support

For issues and questions, please open an issue on GitHub.

---

**Made with ❤️ for Raspberry Pi**

