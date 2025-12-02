#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parking Space Marking Script
Marks parking spaces: Red X for occupied, Green check for empty
Assumes cars are parked in a row
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
import argparse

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

# Import car detection functionality from carDetection.py
try:
    from carDetection import (
        detect_cars_yolo_from_image, 
        get_shared_model,
        VEHICLE_CLASSES,
        YOLO_AVAILABLE
    )
    CARDETECTION_AVAILABLE = True
except ImportError:
    CARDETECTION_AVAILABLE = False
    YOLO_AVAILABLE = False
    VEHICLE_CLASSES = [2, 3, 5, 7]
    print("Warning: carDetection.py not available. Car detection will not work.")
    
    def detect_cars_yolo_from_image(image, model):
        return []
    
    def get_shared_model():
        return None

def detect_parking_lines(image):
    """
    Try to detect parking space lines using edge detection
    Returns: list of vertical line x-coordinates
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)
    
    # Detect vertical lines using HoughLinesP
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                            minLineLength=100, maxLineGap=10)
    
    vertical_lines = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Check if line is mostly vertical
            if abs(x2 - x1) < 20:  # Nearly vertical
                x_center = (x1 + x2) // 2
                vertical_lines.append(x_center)
    
    # Sort and remove duplicates
    vertical_lines = sorted(set(vertical_lines))
    
    # Filter lines that are too close together
    filtered_lines = []
    prev_line = None
    for line in vertical_lines:
        if prev_line is None or abs(line - prev_line) > 30:
            filtered_lines.append(line)
            prev_line = line
    
    return filtered_lines

def divide_into_spaces(image, num_spaces=None):
    """
    Divide image into parking spaces
    If num_spaces is provided, divide equally
    Otherwise, try to detect lines
    Returns: list of space boundaries [(x1, x2), ...]
    """
    height, width = image.shape[:2]
    
    if num_spaces:
        # Divide equally
        space_width = width / num_spaces
        spaces = []
        for i in range(num_spaces):
            x1 = int(i * space_width)
            x2 = int((i + 1) * space_width)
            spaces.append((x1, x2))
        return spaces
    else:
        # Try to detect lines
        lines = detect_parking_lines(image)
        if len(lines) > 1:
            spaces = []
            # Add left edge
            if lines[0] > 20:
                spaces.append((0, lines[0]))
            
            # Add spaces between lines
            for i in range(len(lines) - 1):
                spaces.append((lines[i], lines[i + 1]))
            
            # Add right edge
            if lines[-1] < width - 20:
                spaces.append((lines[-1], width))
            
            return spaces if spaces else [(0, width)]
        else:
            # Fallback: divide into 5 spaces
            print("Could not detect parking lines. Using default 5 spaces.")
            return divide_into_spaces(image, num_spaces=5)

def check_space_occupied(space_x1, space_x2, car_boxes, overlap_threshold=0.3):
    """
    Check if a parking space is occupied by checking if any car overlaps with it
    Returns: True if occupied, False if empty
    """
    space_center = (space_x1 + space_x2) / 2
    space_width = space_x2 - space_x1
    
    for car_x1, car_y1, car_x2, car_y2 in car_boxes:
        car_center = (car_x1 + car_x2) / 2
        car_width = car_x2 - car_x1
        
        # Check if car center is within space bounds
        if space_x1 <= car_center <= space_x2:
            return True
        
        # Check if there's significant overlap
        overlap = min(space_x2, car_x2) - max(space_x1, car_x1)
        if overlap > 0:
            overlap_ratio = overlap / min(space_width, car_width)
            if overlap_ratio >= overlap_threshold:
                return True
    
    return False

def draw_mark(image, x, y, mark_type='check', size=30):
    """
    Draw a mark (X or check) on the image
    mark_type: 'check' for green check, 'x' for red X
    """
    if mark_type == 'check':
        # Green checkmark
        color = (0, 255, 0)
        thickness = 3
        # Draw checkmark: two lines forming a check
        cv2.line(image, (x - size//2, y), 
                (x - size//4, y + size//3), color, thickness)
        cv2.line(image, (x - size//4, y + size//3),
                (x + size//2, y - size//3), color, thickness)
    else:  # 'x'
        # Red X
        color = (0, 0, 255)
        thickness = 3
        # Draw X: two diagonal lines
        cv2.line(image, (x - size//2, y - size//2),
                (x + size//2, y + size//2), color, thickness)
        cv2.line(image, (x - size//2, y + size//2),
                (x + size//2, y - size//2), color, thickness)

def get_pipeline_model():
    """Get or load the YOLO model for pipeline processing"""
    if CARDETECTION_AVAILABLE:
        return get_shared_model()
    return None

def process_image_pipeline(image_path, num_spaces=None):
    """
    Process image through the full pipeline: detection -> marking
    This function is called automatically after each picture is taken
    Returns: path to processed image or None
    """
    from pathlib import Path
    
    img_path = Path(image_path)
    if not img_path.exists():
        print(f"Error: Image '{image_path}' not found!")
        return None
    
    # Get model
    model = get_pipeline_model()
    
    # Process through marking (which includes detection)
    output_dir = Path("marked_spaces")
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"marked_{img_path.name}"
    
    result = mark_parking_spaces(img_path, num_spaces, output_path, model)
    
    if result is not None:
        print(f"Pipeline processing complete: {output_path}")
        return str(output_path)
    return None

def mark_parking_spaces(image_path, num_spaces=None, output_path=None, model=None):
    """
    Main function to mark parking spaces in an image
    """
    # Read image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: Could not read image {image_path}")
        return None
    
    height, width = image.shape[:2]
    
    # Detect cars using carDetection module
    if model:
        car_boxes = detect_cars_yolo_from_image(image, model)
    else:
        print("Warning: No detection model available. Assuming no cars.")
        car_boxes = []
    
    print(f"Detected {len(car_boxes)} vehicle(s)")
    
    # Divide into spaces
    spaces = divide_into_spaces(image, num_spaces)
    print(f"Divided into {len(spaces)} parking space(s)")
    
    # Create a copy for marking
    marked_image = image.copy()
    
    # Check each space and mark it
    occupied_count = 0
    empty_count = 0
    
    for i, (x1, x2) in enumerate(spaces):
        space_center_x = (x1 + x2) // 2
        mark_y = height - 30  # Position mark near bottom of image
        
        is_occupied = check_space_occupied(x1, x2, car_boxes)
        
        if is_occupied:
            draw_mark(marked_image, space_center_x, mark_y, 'x', size=40)
            occupied_count += 1
            print(f"Space {i+1}: OCCUPIED (Red X)")
        else:
            draw_mark(marked_image, space_center_x, mark_y, 'check', size=40)
            empty_count += 1
            print(f"Space {i+1}: EMPTY (Green Check)")
        
        # Draw space boundary (optional, light gray line)
        cv2.line(marked_image, (x1, 0), (x1, height), (128, 128, 128), 1)
    
    # Draw right boundary
    cv2.line(marked_image, (width-1, 0), (width-1, height), (128, 128, 128), 1)
    
    # Add summary text
    summary_text = f"Occupied: {occupied_count} | Empty: {empty_count}"
    cv2.putText(marked_image, summary_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(marked_image, summary_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
    
    # Save or return image
    if output_path:
        cv2.imwrite(str(output_path), marked_image)
        print(f"\nMarked image saved to: {output_path}")
    
    return marked_image

def process_all_images(pictures_dir, output_dir, num_spaces=None):
    """
    Process all images in the pictures directory
    """
    pictures_dir = Path(pictures_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    if not pictures_dir.exists():
        print(f"Error: Pictures directory '{pictures_dir}' not found!")
        return
    
    # Get all image files
    image_files = sorted(pictures_dir.glob("*.jpg")) + sorted(pictures_dir.glob("*.png"))
    
    if not image_files:
        print(f"No images found in '{pictures_dir}' directory!")
        return
    
    print(f"Found {len(image_files)} image(s) to process...\n")
    
    # Load YOLO model if available
    model = get_pipeline_model()
    if model:
        print("Model loaded successfully!\n")
    
    # Process each image
    for img_path in image_files:
        print(f"Processing: {img_path.name}")
        print("-" * 60)
        output_path = output_dir / f"marked_{img_path.name}"
        mark_parking_spaces(img_path, num_spaces, output_path, model)
        print()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Mark parking spaces: Red X for occupied, Green check for empty"
    )
    parser.add_argument("--image", type=str, 
                       help="Process a single image file")
    parser.add_argument("--spaces", type=int,
                       help="Number of parking spaces (if not specified, will try to detect)")
    parser.add_argument("--input-dir", type=str, default="pictures",
                       help="Input directory with pictures (default: pictures)")
    parser.add_argument("--output-dir", type=str, default="marked_spaces",
                       help="Output directory for marked images (default: marked_spaces)")
    
    args = parser.parse_args()
    
    if args.image:
        # Process single image
        img_path = Path(args.image)
        if not img_path.exists():
            print(f"Error: Image '{args.image}' not found!")
            exit(1)
        
        output_path = Path("marked_spaces") / f"marked_{img_path.name}"
        output_path.parent.mkdir(exist_ok=True)
        
        # Load model if available
        model = get_pipeline_model()
        if model:
            print("Model loaded!\n")
        
        mark_parking_spaces(img_path, args.spaces, output_path, model)
    else:
        # Process all images in directory
        process_all_images(args.input_dir, args.output_dir, args.spaces)

