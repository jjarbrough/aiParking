#!/usr/bin/env python3
"""
Parking Space Status Web Application
Displays parking spaces with checkmarks (empty) and X's (occupied) in order
"""

import sys

try:
    from flask import Flask, render_template_string, jsonify  # type: ignore
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False
    Flask = None  # type: ignore
    render_template_string = None  # type: ignore
    jsonify = None  # type: ignore
    print("Error: Flask is not installed.")
    print("Install with: pip install flask")
    print("Or install all requirements: pip install -r requirements.txt")
    sys.exit(1)

from pathlib import Path
import cv2
import numpy as np
from datetime import datetime
import json

# Import functions from marking.py and carDetection.py
try:
    from marking import (  # type: ignore
        divide_into_spaces, check_space_occupied
    )
    from carDetection import (  # type: ignore
        detect_cars_yolo_from_image, get_shared_model,
        VEHICLE_CLASSES, YOLO_AVAILABLE
    )
    # Alias for compatibility
    detect_cars_yolo = detect_cars_yolo_from_image
    CARDETECTION_AVAILABLE = True
except ImportError:
    # Fallback if modules aren't available
    VEHICLE_CLASSES = [2, 3, 5, 7]
    YOLO_AVAILABLE = False
    CARDETECTION_AVAILABLE = False
    
    # Fallback function implementations
    def detect_cars_yolo(image, model):
        """Fallback: return empty list if modules not available"""
        return []
    
    def get_shared_model():
        return None
    
    def divide_into_spaces(image, num_spaces=None):
        """Fallback: divide image into equal spaces"""
        height, width = image.shape[:2]
        num = num_spaces or 5
        space_width = width / num
        return [(int(i * space_width), int((i + 1) * space_width)) 
                for i in range(num)]
    
    def check_space_occupied(space_x1, space_x2, car_boxes, overlap_threshold=0.3):
        """Fallback: check if space is occupied"""
        for car_x1, car_y1, car_x2, car_y2 in car_boxes:
            car_center = (car_x1 + car_x2) / 2
            if space_x1 <= car_center <= space_x2:
                return True
            overlap = min(space_x2, car_x2) - max(space_x1, car_x1)
            if overlap > 0:
                space_width = space_x2 - space_x1
                car_width = car_x2 - car_x1
                overlap_ratio = overlap / min(space_width, car_width)
                if overlap_ratio >= overlap_threshold:
                    return True
        return False

app = Flask(__name__)

# Configuration
PICTURES_DIR = Path("pictures")
NUM_SPACES = None  # Set to a number to override auto-detection

# Global model (load once)
model = None

def load_model():
    """Load YOLO model if available"""
    global model
    if model is None and CARDETECTION_AVAILABLE:
        model = get_shared_model()
        if model:
            print("YOLO model loaded successfully")
    elif model is None and YOLO_AVAILABLE:
        try:
            from ultralytics import YOLO  # type: ignore
            model = YOLO('yolov8n.pt')
            print("YOLO model loaded successfully")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
    return model

def get_latest_image():
    """Get the most recent image from pictures directory"""
    if not PICTURES_DIR.exists():
        return None
    
    image_files = list(PICTURES_DIR.glob("*.jpg")) + list(PICTURES_DIR.glob("*.png"))
    if not image_files:
        return None
    
    # Sort by modification time, get most recent
    latest = max(image_files, key=lambda p: p.stat().st_mtime)
    return latest

def analyze_parking_spaces(image_path, num_spaces=None):
    """
    Analyze parking spaces in an image
    Returns: list of space statuses (True=occupied, False=empty)
    """
    if image_path is None or not image_path.exists():
        return None, 0
    
    # Read image
    image = cv2.imread(str(image_path))
    if image is None:
        return None, 0
    
    # Load model
    model = load_model()
    
    # Detect cars
    if model:
        try:
            car_boxes = detect_cars_yolo(image, model)
        except:
            car_boxes = []
    else:
        car_boxes = []
    
    # Divide into spaces
    try:
        spaces = divide_into_spaces(image, num_spaces or NUM_SPACES)
    except:
        # Fallback: divide equally into 5 spaces
        height, width = image.shape[:2]
        num = num_spaces or NUM_SPACES or 5
        space_width = width / num
        spaces = [(int(i * space_width), int((i + 1) * space_width)) 
                  for i in range(num)]
    
    # Check each space
    space_statuses = []
    for x1, x2 in spaces:
        is_occupied = check_space_occupied(x1, x2, car_boxes)
        space_statuses.append(is_occupied)
    
    return space_statuses, len(car_boxes)

# HTML Template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Parking Space Status</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            padding: 30px;
        }
        
        h1 {
            text-align: center;
            color: #333;
            margin-bottom: 10px;
            font-size: 2.5em;
        }
        
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-size: 1.1em;
        }
        
        .stats {
            display: flex;
            justify-content: center;
            gap: 30px;
            margin-bottom: 30px;
            flex-wrap: wrap;
        }
        
        .stat-box {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px 40px;
            border-radius: 15px;
            text-align: center;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        
        .stat-box h2 {
            font-size: 2.5em;
            margin-bottom: 5px;
        }
        
        .stat-box p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        
        .spaces-container {
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 20px;
            margin-top: 30px;
        }
        
        .space {
            width: 120px;
            height: 150px;
            border: 3px solid #ddd;
            border-radius: 15px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            background: #f9f9f9;
            transition: all 0.3s ease;
            position: relative;
        }
        
        .space:hover {
            transform: translateY(-5px);
            box-shadow: 0 10px 25px rgba(0,0,0,0.2);
        }
        
        .space.occupied {
            border-color: #ff4444;
            background: #ffe6e6;
        }
        
        .space.empty {
            border-color: #44ff44;
            background: #e6ffe6;
        }
        
        .space-number {
            position: absolute;
            top: 10px;
            left: 10px;
            font-weight: bold;
            color: #666;
            font-size: 0.9em;
        }
        
        .space-icon {
            font-size: 60px;
            margin: 20px 0;
        }
        
        .space.occupied .space-icon {
            color: #ff0000;
        }
        
        .space.empty .space-icon {
            color: #00aa00;
        }
        
        .space-label {
            font-weight: bold;
            font-size: 0.9em;
            color: #333;
            margin-top: 10px;
        }
        
        .last-update {
            text-align: center;
            color: #666;
            margin-top: 30px;
            font-size: 0.9em;
        }
        
        .refresh-btn {
            display: block;
            margin: 20px auto;
            padding: 12px 30px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 25px;
            font-size: 1.1em;
            cursor: pointer;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
            transition: all 0.3s ease;
        }
        
        .refresh-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(0,0,0,0.3);
        }
        
        .no-data {
            text-align: center;
            padding: 40px;
            color: #666;
            font-size: 1.2em;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚗 Parking Space Monitor</h1>
        <p class="subtitle">Real-time parking space availability</p>
        
        <div id="content">
            <div class="no-data">Loading parking space data...</div>
        </div>
        
        <button class="refresh-btn" onclick="updateStatus()">🔄 Refresh Status</button>
        
        <div class="last-update" id="lastUpdate"></div>
    </div>
    
    <script>
        function updateStatus() {
            fetch('/api/status')
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        document.getElementById('content').innerHTML = 
                            '<div class="no-data">' + data.error + '</div>';
                        return;
                    }
                    
                    const spaces = data.spaces;
                    const totalSpaces = spaces.length;
                    const occupied = spaces.filter(s => s.occupied).length;
                    const empty = totalSpaces - occupied;
                    
                    // Update stats
                    let html = `
                        <div class="stats">
                            <div class="stat-box">
                                <h2>${totalSpaces}</h2>
                                <p>Total Spaces</p>
                            </div>
                            <div class="stat-box" style="background: linear-gradient(135deg, #ff4444 0%, #cc0000 100%);">
                                <h2>${occupied}</h2>
                                <p>Occupied</p>
                            </div>
                            <div class="stat-box" style="background: linear-gradient(135deg, #44ff44 0%, #00aa00 100%);">
                                <h2>${empty}</h2>
                                <p>Available</p>
                            </div>
                        </div>
                        <div class="spaces-container">
                    `;
                    
                    // Display spaces in order
                    spaces.forEach((space, index) => {
                        const status = space.occupied ? 'occupied' : 'empty';
                        const icon = space.occupied ? '✗' : '✓';
                        const label = space.occupied ? 'OCCUPIED' : 'EMPTY';
                        
                        html += `
                            <div class="space ${status}">
                                <div class="space-number">#${index + 1}</div>
                                <div class="space-icon">${icon}</div>
                                <div class="space-label">${label}</div>
                            </div>
                        `;
                    });
                    
                    html += '</div>';
                    document.getElementById('content').innerHTML = html;
                    
                    // Update timestamp
                    const now = new Date();
                    document.getElementById('lastUpdate').textContent = 
                        'Last updated: ' + now.toLocaleString();
                })
                .catch(error => {
                    document.getElementById('content').innerHTML = 
                        '<div class="no-data">Error loading data: ' + error + '</div>';
                });
        }
        
        // Initial load
        updateStatus();
        
        // Auto-refresh every 15 seconds
        setInterval(updateStatus, 15000);
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    """Main page"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/status')
def get_status():
    """API endpoint to get parking space status"""
    try:
        # Get latest image
        latest_image = get_latest_image()
        
        if latest_image is None:
            return jsonify({
                'error': 'No images found. Please run pictures.py to capture images first.',
                'spaces': []
            })
        
        # Analyze parking spaces
        space_statuses, car_count = analyze_parking_spaces(latest_image, NUM_SPACES)
        
        if space_statuses is None:
            return jsonify({
                'error': 'Could not analyze image.',
                'spaces': []
            })
        
        # Format response
        spaces = [
            {'occupied': status, 'space_number': i + 1}
            for i, status in enumerate(space_statuses)
        ]
        
        return jsonify({
            'spaces': spaces,
            'total_spaces': len(spaces),
            'occupied': sum(space_statuses),
            'empty': len(space_statuses) - sum(space_statuses),
            'cars_detected': car_count,
            'image': str(latest_image.name),
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({
            'error': f'Error: {str(e)}',
            'spaces': []
        })

if __name__ == '__main__':
    print("Starting Parking Space Status Web Application...")
    print("Open your browser and navigate to: http://localhost:5000")
    print("Press Ctrl+C to stop")
    app.run(host='0.0.0.0', port=5000, debug=True)

