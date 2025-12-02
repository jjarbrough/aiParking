# Raspberry Pi Setup Guide

**Compatible with:** Raspberry Pi 4, Raspberry Pi 5, and newer models

**Note for Raspberry Pi 5 users:** The Pi 5's improved performance (2.4GHz quad-core CPU) will provide faster YOLO inference and better overall system performance. All code is fully compatible with Pi 5.

## Step 1: Prepare Files on Windows

1. **Copy the entire `aiParking` folder to your thumb drive:**
   - Plug in your USB thumb drive
   - Navigate to `C:\Users\jjarb\aiParking`
   - Copy all files:
     - `pictures.py`
     - `carDetection.py`
     - `marking.py`
     - `frontend.py`
     - `requirements.txt`
   - Paste them into a folder on your thumb drive (e.g., `aiParking`)

## Step 2: Transfer to Raspberry Pi

1. **Insert the thumb drive into your Raspberry Pi**
2. **Open a terminal on the Raspberry Pi**
3. **Find your thumb drive:**
   ```bash
   lsblk
   ```
   Look for your USB device (usually `/dev/sda1` or similar)

4. **Create a mount point and mount the drive:**
   ```bash
   sudo mkdir -p /mnt/usb
   sudo mount /dev/sda1 /mnt/usb
   ```
   (Replace `sda1` with your actual device)

5. **Copy files to your home directory:**
   ```bash
   mkdir -p ~/aiParking
   cp -r /mnt/usb/aiParking/* ~/aiParking/
   cd ~/aiParking
   ```

6. **Unmount the drive:**
   ```bash
   sudo umount /mnt/usb
   ```

## Step 3: Enable Camera on Raspberry Pi

**Method 1: Using raspi-config (if Camera option is available)**
1. **Enable the camera interface:**
   ```bash
   sudo raspi-config
   ```
   - Navigate to: **Interface Options** → **Camera** → **Enable**
   - Reboot if prompted:
     ```bash
     sudo reboot
     ```

**Method 2: Manual configuration (if Camera option is missing)**
On newer Raspberry Pi OS versions (especially Pi 5), the camera might already be enabled, or you may need to enable it manually:

1. **Install libcamera tools (if not already installed):**
   ```bash
   sudo apt update
   sudo apt install -y libcamera-apps
   ```

2. **Check if camera is already enabled:**
   ```bash
   libcamera-hello
   ```
   If this works, your camera is already enabled! Skip to testing below.
   
   **If `libcamera-hello` command not found:**
   - You might be on an older Raspberry Pi OS that uses the legacy camera interface
   - Skip to "Alternative: Test with Python" below

2. **If camera doesn't work, enable it manually:**
   ```bash
   sudo raspi-config
   ```
   - Go to **Advanced Options** → **Legacy Camera** (or look for camera-related options)
   - OR manually edit the config file:
     ```bash
     sudo nano /boot/firmware/config.txt
     ```
     (On older Pi OS: `/boot/config.txt`)
   - Look for `camera_auto_detect=1` - this should be present on Pi 5
   - If you see `#camera_auto_detect=1` (commented out), remove the `#`
   - Save (Ctrl+X, then Y, then Enter)
   - Reboot:
     ```bash
     sudo reboot
     ```

**Method 3: For Raspberry Pi 5 specifically**
On Pi 5 with Raspberry Pi OS Bookworm, the camera is usually auto-detected. If it's not working:

1. **Check camera connection** - Make sure the camera ribbon cable is properly seated
2. **Verify camera is detected:**
   ```bash
   libcamera-hello --list-cameras
   ```
3. **If no cameras found, check the config:**
   ```bash
   cat /boot/firmware/config.txt | grep camera
   ```
   You should see `camera_auto_detect=1`

**Test the camera:**

**Option 1: Using libcamera-hello (newer Pi OS):**
```bash
libcamera-hello
```
Press Ctrl+C to exit. If you see a camera preview, it's working!

**Option 2: Alternative - Test with Python directly:**
If `libcamera-hello` is not available, you can test the camera using Python:
```bash
cd ~/aiParking
python3 -c "from picamera2 import Picamera2; cam = Picamera2(); cam.start(); print('Camera works!'); cam.stop()"
```

**Option 3: Test with legacy camera (older Pi OS):**
If you're on an older Raspberry Pi OS, test with:
```bash
python3 -c "from picamera import PiCamera; cam = PiCamera(); cam.start_preview(); print('Camera works! Press Ctrl+C'); import time; time.sleep(5); cam.stop_preview()"
```

**Note:** The `pictures.py` script automatically detects which camera interface is available and uses the appropriate one.

## Step 4: Install Python Dependencies

1. **Update package list:**
   ```bash
   sudo apt update
   ```

2. **Install system dependencies:**
   ```bash
   sudo apt install -y python3-pip python3-picamera2 python3-numpy python3-dev
   ```
   
   **Note:** We install OpenCV via pip (not apt) as it's more reliable and up-to-date on Raspberry Pi.
   
   **For Raspberry Pi 5:** Make sure you're running Raspberry Pi OS (Bookworm or newer) which includes picamera2 by default. If you get errors, update first:
   ```bash
   sudo apt update && sudo apt upgrade -y
   ```

3. **Install Python packages:**

   **Option A: Use --break-system-packages (Recommended for Raspberry Pi):**
   ```bash
   cd ~/aiParking
   pip3 install --break-system-packages -r requirements.txt
   ```
   
   **Option B: Use a virtual environment (More isolated):**
   ```bash
   cd ~/aiParking
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
   **Note:** If using a virtual environment, you'll need to activate it each time:
   ```bash
   source ~/aiParking/venv/bin/activate
   ```
   Then run your scripts normally.
   
   **Note:** Installation may take 10-20 minutes as it downloads and installs:
   - OpenCV (large package, will compile on Pi)
   - Ultralytics YOLO (will download model on first run)
   - Flask
   - NumPy
   
   **If OpenCV installation fails or takes too long**, you can try installing a pre-built wheel:
   ```bash
   pip3 install --break-system-packages opencv-python-headless
   ```
   (The `-headless` version doesn't include GUI features but works fine for our use case)

## Step 5: Test the Setup

1. **Run automated tests (recommended first):**
   ```bash
   cd ~/aiParking
   python3 test_ai_parking.py
   ```
   This will test:
   - Parking space division logic
   - Car detection functionality
   - Image processing pipeline
   - Module imports and integration
   
   You should see test results showing passed/skipped tests. Some tests may be skipped if YOLO model isn't loaded yet (that's okay).

2. **Test picture capture (run for a few seconds, then Ctrl+C):**
   ```bash
   python3 pictures.py
   ```
   Check that images are saved in the `pictures/` folder

3. **Test the web frontend:**
   ```bash
   python3 frontend.py
   ```
   - Open a browser on your Raspberry Pi or another device on the same network
   - Navigate to: `http://localhost:5000` (or `http://[RASPBERRY_PI_IP]:5000`)
   - You should see the parking space interface

## Step 6: Run the Full System

You'll need **two terminal windows**:

**Terminal 1 - Camera and Processing:**
```bash
cd ~/aiParking
python3 pictures.py
```
This will:
- Take pictures every 15 seconds
- Automatically process them through the pipeline
- Detect cars and mark parking spaces

**Terminal 2 - Web Interface:**
```bash
cd ~/aiParking
python3 frontend.py
```
This will:
- Start the web server
- Display parking space status
- Auto-update every 15 seconds

**Access the web interface:**
- On Raspberry Pi: `http://localhost:5000`
- From another device: `http://[RASPBERRY_PI_IP]:5000`
  - Find your Pi's IP: `hostname -I`

## Step 7: Make Scripts Run on Boot (Optional)

If you want the system to start automatically:

1. **Create a systemd service for pictures.py:**
   ```bash
   sudo nano /etc/systemd/system/aiparking-camera.service
   ```
   
   Add this content:
   ```
   [Unit]
   Description=AI Parking Camera Service
   After=network.target

   [Service]
   Type=simple
   User=pi
   WorkingDirectory=/home/pi/aiParking
   ExecStart=/usr/bin/python3 /home/pi/aiParking/pictures.py
   Restart=always

   [Install]
   WantedBy=multi-user.target
   ```

2. **Create a systemd service for frontend.py:**
   ```bash
   sudo nano /etc/systemd/system/aiparking-frontend.service
   ```
   
   Add this content:
   ```
   [Unit]
   Description=AI Parking Web Frontend
   After=network.target

   [Service]
   Type=simple
   User=pi
   WorkingDirectory=/home/pi/aiParking
   ExecStart=/usr/bin/python3 /home/pi/aiParking/frontend.py
   Restart=always

   [Install]
   WantedBy=multi-user.target
   ```

3. **Enable and start services:**
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable aiparking-camera.service
   sudo systemctl enable aiparking-frontend.service
   sudo systemctl start aiparking-camera.service
   sudo systemctl start aiparking-frontend.service
   ```

4. **Check status:**
   ```bash
   sudo systemctl status aiparking-camera.service
   sudo systemctl status aiparking-frontend.service
   ```

## Troubleshooting

**Camera not working:**
- Check camera is enabled: `sudo raspi-config`
- Check camera connection
- Try: `libcamera-hello`

**Import errors:**
- Make sure all dependencies are installed: `pip3 install --break-system-packages -r requirements.txt`
- Check Python version: `python3 --version` (should be 3.7+)

**NumPy binary incompatibility error:**
If you see: `ValueError: numpy.dtype size changed, may indicate binary incompatibility`

This happens when numpy and simplejpeg (used by picamera2) are compiled against different numpy versions. Fix it by:
```bash
# Step 1: Reinstall numpy first
pip3 install --break-system-packages --force-reinstall --no-cache-dir numpy

# Step 2: Reinstall simplejpeg (comes with picamera2)
pip3 install --break-system-packages --force-reinstall --no-cache-dir simplejpeg

# Step 3: Reinstall other packages
pip3 install --break-system-packages --force-reinstall -r requirements.txt
```

**Unicode encoding errors (logging):**
If you see: `UnicodeEncodeError: 'latin-1' codec can't encode character`

The scripts now automatically configure logging to use UTF-8 encoding. If you still see this error:
```bash
export PYTHONIOENCODING=utf-8
python3 pictures.py
```

Or add this to your shell profile (`~/.bashrc` or `~/.profile`):
```bash
export PYTHONIOENCODING=utf-8
```

**Web interface not accessible:**
- Check firewall: `sudo ufw allow 5000`
- Check if frontend.py is running
- Verify IP address: `hostname -I`

**Model download issues:**
- First run of YOLO will download ~6MB model file
- Ensure internet connection is active
- Model will be cached for future use

## File Structure

After setup, your `~/aiParking` folder should contain:
```
aiParking/
├── pictures.py          # Camera script
├── carDetection.py      # Car detection module
├── marking.py            # Parking space marking
├── frontend.py           # Web interface
├── test_ai_parking.py    # Test suite
├── requirements.txt      # Python dependencies
├── SETUP_GUIDE.md        # This guide
├── pictures/            # Captured images (created automatically)
├── marked_spaces/       # Processed images (created automatically)
└── detected_cars/       # Detection results (created automatically)
```

## Quick Start Commands

**Manual start:**
```bash
# Terminal 1
cd ~/aiParking && python3 pictures.py

# Terminal 2  
cd ~/aiParking && python3 frontend.py
```

**Stop services (if using systemd):**
```bash
sudo systemctl stop aiparking-camera.service
sudo systemctl stop aiparking-frontend.service
```

**View logs:**
```bash
sudo journalctl -u aiparking-camera.service -f
sudo journalctl -u aiparking-frontend.service -f
```

