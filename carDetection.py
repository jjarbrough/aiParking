#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Car Detection Script
Analyzes pictures from pictures.py and detects how many cars are in each photo
"""

import os
import sys
import cv2
from pathlib import Path

# Fix encoding issues for terminal output
import io
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Fix logging encoding issues (must be done before importing ultralytics)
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

try:
    from ultralytics import YOLO  # type: ignore
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    YOLO = None  # type: ignore
    print("Warning: ultralytics (YOLOv8) not installed.")
    print("For best results, install with: pip install ultralytics")
    print("Falling back to OpenCV DNN method...")

# Directory where pictures are stored
pictures_dir = Path("pictures")
output_dir = Path("detected_cars")
output_dir.mkdir(exist_ok=True)

# COCO class IDs for vehicles (car=2, motorcycle=3, bus=5, truck=7)
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck

# Global model cache for shared use
_shared_model = None

def get_shared_model():
    """Get or load the YOLO model for shared use across modules"""
    global _shared_model
    if _shared_model is None and YOLO_AVAILABLE:
        try:
            _shared_model = YOLO('yolov8n.pt')
            print("Shared YOLO model loaded")
        except Exception as e:
            print(f"Error loading shared YOLO model: {e}")
    return _shared_model

def detect_cars_yolo_from_image(image, model):
    """
    Detect cars in image (numpy array) using YOLO model
    Returns: list of bounding boxes [(x1, y1, x2, y2), ...]
    This function is used by marking.py for pipeline processing
    """
    results = model(image)
    car_boxes = []
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            class_id = int(box.cls[0])
            if class_id in VEHICLE_CLASSES:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                car_boxes.append((int(x1), int(y1), int(x2), int(y2)))
    
    return car_boxes

def detect_cars_yolo(image_path, model, save_annotated=True):
    """
    Detect cars using YOLOv8 model
    Returns: number of cars detected, annotated image (if save_annotated)
    """
    # Run inference
    results = model(str(image_path))
    
    car_count = 0
    annotated_img = None
    
    for result in results:
        # Get boxes and class IDs
        boxes = result.boxes
        for box in boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            
            # Check if it's a vehicle class (car, motorcycle, bus, truck)
            if class_id in VEHICLE_CLASSES:
                car_count += 1
        
        if save_annotated:
            annotated_img = result.plot()
    
    return car_count, annotated_img

def detect_cars_opencv_dnn(image_path, save_annotated=True):
    """
    Detect cars using OpenCV DNN with YOLOv3
    Returns: number of cars detected, annotated image (if save_annotated)
    """
    # Load YOLOv3 weights and config (will download if not present)
    weights_url = "https://github.com/pjreddie/darknet/raw/master/cfg/yolov3.weights"
    config_url = "https://github.com/pjreddie/darknet/raw/master/cfg/yolov3.cfg"
    names_url = "https://github.com/pjreddie/darknet/raw/master/data/coco.names"
    
    weights_path = Path("yolov3.weights")
    config_path = Path("yolov3.cfg")
    names_path = Path("coco.names")
    
    # Check if files exist, if not, provide instructions
    if not weights_path.exists() or not config_path.exists() or not names_path.exists():
        print("\n" + "="*60)
        print("OpenCV DNN method requires YOLOv3 files.")
        print("Please download:")
        print(f"  - {weights_url}")
        print(f"  - {config_url}")
        print(f"  - {names_url}")
        print("Place them in the same directory as this script.")
        print("="*60 + "\n")
        return 0, None
    
    # Load YOLO
    net = cv2.dnn.readNet(str(weights_path), str(config_path))
    
    # Get output layer names
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    
    # Load class names
    with open(names_path, 'r') as f:
        classes = [line.strip() for line in f.readlines()]
    
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        return 0, None
    
    height, width, channels = img.shape
    
    # Prepare image for YOLO
    blob = cv2.dnn.blobFromImage(img, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outputs = net.forward(output_layers)
    
    # Process detections
    boxes = []
    confidences = []
    class_ids = []
    
    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = scores.argmax()
            confidence = scores[class_id]
            
            if confidence > 0.5 and class_id in VEHICLE_CLASSES:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
    
    # Apply non-maximum suppression
    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
    
    car_count = len(indices) if len(indices) > 0 else 0
    
    # Draw boxes on image if requested
    annotated_img = None
    if save_annotated:
        annotated_img = img.copy()
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                label = f"{classes[class_ids[i]]}: {confidences[i]:.2f}"
                cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(annotated_img, label, (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return car_count, annotated_img

def analyze_all_pictures(use_yolo=True, save_annotated=True):
    """
    Analyze all pictures in the pictures directory
    """
    if not pictures_dir.exists():
        print(f"Error: Pictures directory '{pictures_dir}' not found!")
        print("Run pictures.py first to capture some images.")
        return
    
    # Get all image files
    image_files = sorted(pictures_dir.glob("*.jpg")) + sorted(pictures_dir.glob("*.png"))
    
    if not image_files:
        print(f"No images found in '{pictures_dir}' directory!")
        return
    
    print(f"Found {len(image_files)} image(s) to analyze...\n")
    
    # Initialize model if using YOLO
    model = None
    if use_yolo and YOLO_AVAILABLE:
        try:
            print("Loading YOLOv8 model (this may take a moment on first run)...")
            model = YOLO('yolov8n.pt')  # nano model - faster, good for Raspberry Pi
            print("Model loaded successfully!\n")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            print("Falling back to OpenCV DNN method...\n")
            use_yolo = False
    
    # Analyze each image
    results = []
    for img_path in image_files:
        print(f"Analyzing: {img_path.name}")
        
        if use_yolo and model:
            car_count, annotated_img = detect_cars_yolo(img_path, model, save_annotated)
        else:
            car_count, annotated_img = detect_cars_opencv_dnn(img_path, save_annotated)
        
        results.append((img_path.name, car_count))
        print(f"  -> Detected {car_count} vehicle(s)")
        
        # Save annotated image if requested
        if save_annotated and annotated_img is not None:
            output_path = output_dir / f"detected_{img_path.name}"
            cv2.imwrite(str(output_path), annotated_img)
            print(f"  -> Saved annotated image: {output_path}")
        
        print()
    
    # Print summary
    print("="*60)
    print("SUMMARY")
    print("="*60)
    total_cars = sum(count for _, count in results)
    for filename, count in results:
        print(f"{filename}: {count} vehicle(s)")
    print(f"\nTotal vehicles detected across all images: {total_cars}")
    print("="*60)

def process_image_for_pipeline(image_path, use_yolo=True):
    """
    Process a single image for the pipeline
    Returns: image_path (for next step in pipeline)
    """
    img_path = Path(image_path)
    if not img_path.exists():
        print(f"Error: Image '{image_path}' not found!")
        return None
    
    # Quick detection - just verify image is valid
    # Full processing happens in marking.py
    print(f"Image captured: {img_path.name}")
    return str(img_path)

def analyze_single_picture(image_path, use_yolo=True, save_annotated=True):
    """
    Analyze a single picture
    """
    img_path = Path(image_path)
    if not img_path.exists():
        print(f"Error: Image '{image_path}' not found!")
        return
    
    print(f"Analyzing: {img_path.name}\n")
    
    # Initialize model if using YOLO
    model = None
    if use_yolo and YOLO_AVAILABLE:
        try:
            print("Loading YOLOv8 model...")
            model = YOLO('yolov8n.pt')
            print("Model loaded!\n")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            print("Falling back to OpenCV DNN method...\n")
            use_yolo = False
    
    if use_yolo and model:
        car_count, annotated_img = detect_cars_yolo(img_path, model, save_annotated)
    else:
        car_count, annotated_img = detect_cars_opencv_dnn(img_path, save_annotated)
    
    print(f"Detected {car_count} vehicle(s)")
    
    if save_annotated and annotated_img is not None:
        output_path = output_dir / f"detected_{img_path.name}"
        cv2.imwrite(str(output_path), annotated_img)
        print(f"Saved annotated image: {output_path}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Detect cars in pictures")
    parser.add_argument("--image", type=str, help="Analyze a single image file")
    parser.add_argument("--no-annotate", action="store_true", 
                       help="Don't save annotated images")
    parser.add_argument("--opencv", action="store_true",
                       help="Force use of OpenCV DNN instead of YOLO")
    
    args = parser.parse_args()
    
    save_annotated = not args.no_annotate
    use_yolo = not args.opencv
    
    if args.image:
        analyze_single_picture(args.image, use_yolo, save_annotated)
    else:
        analyze_all_pictures(use_yolo, save_annotated)

