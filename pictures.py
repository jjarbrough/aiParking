#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Raspberry Pi Camera Script
Takes a picture every 15 seconds and processes through pipeline
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Fix encoding issues for terminal output
import io
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Fix logging encoding issues (must be done before importing modules that use logging)
import logging
# Configure root logger to use UTF-8 encoding
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
# Ensure all handlers use UTF-8 encoding
for handler in logging.root.handlers:
    if hasattr(handler, 'stream') and hasattr(handler.stream, 'buffer'):
        handler.setStream(io.TextIOWrapper(handler.stream.buffer, encoding='utf-8', errors='replace'))

# Set environment variable to prevent numpy compatibility issues
os.environ['NUMPY_EXPERIMENTAL_DTYPE_API'] = '1'
# Set environment variable for UTF-8 encoding
os.environ['PYTHONIOENCODING'] = 'utf-8'

# Import pipeline processing
try:
    from marking import process_image_pipeline
    PIPELINE_AVAILABLE = True
except ImportError:
    PIPELINE_AVAILABLE = False
    print("Warning: marking.py not available. Images will be saved but not processed.")

try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
except ImportError:
    PICAMERA2_AVAILABLE = False
    try:
        from picamera import PiCamera
        PICAMERA_AVAILABLE = True
    except ImportError:
        PICAMERA_AVAILABLE = False
        print("Error: Neither picamera2 nor picamera is installed.")
        print("Install with: sudo apt install python3-picamera2")
        exit(1)

# Create output directory for pictures
output_dir = Path("pictures")
output_dir.mkdir(exist_ok=True)

def take_picture_picamera2():
    """Take a picture using picamera2 (modern Raspberry Pi OS)"""
    camera = Picamera2()
    camera.start()
    
    try:
        picture_count = 0
        print("Starting to take pictures every 15 seconds...")
        print("Press Ctrl+C to stop")
        
        while True:
            # Generate filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = output_dir / f"image_{timestamp}.jpg"
            
            # Take picture
            camera.capture_file(str(filename))
            picture_count += 1
            print(f"Picture {picture_count} saved: {filename}")
            
            # Process through pipeline: detection -> marking
            if PIPELINE_AVAILABLE:
                try:
                    print("Processing through pipeline...")
                    process_image_pipeline(filename)
                    print("Pipeline processing complete.\n")
                except Exception as e:
                    print(f"Error in pipeline processing: {e}\n")
            
            # Wait 15 seconds
            time.sleep(15)
            
    except KeyboardInterrupt:
        print("\nStopping camera...")
    finally:
        camera.stop()
        camera.close()
        print("Camera closed.")

def take_picture_picamera():
    """Take a picture using picamera (older Raspberry Pi OS)"""
    camera = PiCamera()
    camera.resolution = (1920, 1080)  # Set resolution
    
    try:
        picture_count = 0
        print("Starting to take pictures every 15 seconds...")
        print("Press Ctrl+C to stop")
        
        while True:
            # Generate filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = output_dir / f"image_{timestamp}.jpg"
            
            # Take picture
            camera.capture(str(filename))
            picture_count += 1
            print(f"Picture {picture_count} saved: {filename}")
            
            # Process through pipeline: detection -> marking
            if PIPELINE_AVAILABLE:
                try:
                    print("Processing through pipeline...")
                    process_image_pipeline(filename)
                    print("Pipeline processing complete.\n")
                except Exception as e:
                    print(f"Error in pipeline processing: {e}\n")
            
            # Wait 15 seconds
            time.sleep(15)
            
    except KeyboardInterrupt:
        print("\nStopping camera...")
    finally:
        camera.close()
        print("Camera closed.")

if __name__ == "__main__":
    if PICAMERA2_AVAILABLE:
        take_picture_picamera2()
    elif PICAMERA_AVAILABLE:
        take_picture_picamera()

