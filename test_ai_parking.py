#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Suite for AI Parking System
Tests car detection, parking space marking, and pipeline integration
"""

import os
import sys
import unittest
from pathlib import Path
import numpy as np
import cv2

# Fix encoding issues
import io
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Set environment variables
os.environ['NUMPY_EXPERIMENTAL_DTYPE_API'] = '1'
os.environ['PYTHONIOENCODING'] = 'utf-8'

# Import modules to test
try:
    from carDetection import (
        get_shared_model,
        detect_cars_yolo_from_image,
        VEHICLE_CLASSES,
        YOLO_AVAILABLE
    )
    CARDETECTION_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import carDetection: {e}")
    CARDETECTION_AVAILABLE = False

try:
    from marking import (
        divide_into_spaces,
        check_space_occupied,
        draw_mark,
        mark_parking_spaces,
        process_image_pipeline
    )
    MARKING_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import marking: {e}")
    MARKING_AVAILABLE = False


class TestParkingSpaceLogic(unittest.TestCase):
    """Test parking space division and occupancy logic"""
    
    def setUp(self):
        """Create a test image"""
        self.test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        self.test_image[:] = (100, 100, 100)  # Gray background
    
    def test_divide_into_spaces_fixed_number(self):
        """Test dividing image into fixed number of spaces"""
        if not MARKING_AVAILABLE:
            self.skipTest("marking module not available")
        
        spaces = divide_into_spaces(self.test_image, num_spaces=5)
        
        # Should have 5 spaces
        self.assertEqual(len(spaces), 5)
        
        # Check space boundaries
        self.assertEqual(spaces[0][0], 0)  # First space starts at 0
        self.assertGreater(spaces[-1][1], spaces[-1][0])  # Last space has width
        
        # Check spaces are contiguous
        for i in range(len(spaces) - 1):
            self.assertEqual(spaces[i][1], spaces[i+1][0])
    
    def test_divide_into_spaces_auto(self):
        """Test automatic space division"""
        if not MARKING_AVAILABLE:
            self.skipTest("marking module not available")
        
        spaces = divide_into_spaces(self.test_image, num_spaces=None)
        
        # Should return at least one space
        self.assertGreater(len(spaces), 0)
        
        # Check space boundaries are valid
        for x1, x2 in spaces:
            self.assertGreater(x2, x1)
            self.assertGreaterEqual(x1, 0)
            self.assertLessEqual(x2, self.test_image.shape[1])
    
    def test_check_space_occupied_with_car(self):
        """Test space occupancy detection when car is present"""
        if not MARKING_AVAILABLE:
            self.skipTest("marking module not available")
        
        # Car box in the middle of space
        car_boxes = [(300, 200, 400, 300)]  # (x1, y1, x2, y2)
        space_x1, space_x2 = 250, 450
        
        is_occupied = check_space_occupied(space_x1, space_x2, car_boxes)
        self.assertTrue(is_occupied, "Space should be occupied when car is present")
    
    def test_check_space_occupied_without_car(self):
        """Test space occupancy detection when no car is present"""
        if not MARKING_AVAILABLE:
            self.skipTest("marking module not available")
        
        car_boxes = []  # No cars
        space_x1, space_x2 = 250, 450
        
        is_occupied = check_space_occupied(space_x1, space_x2, car_boxes)
        self.assertFalse(is_occupied, "Space should be empty when no cars")
    
    def test_check_space_occupied_car_outside(self):
        """Test space occupancy when car is outside the space"""
        if not MARKING_AVAILABLE:
            self.skipTest("marking module not available")
        
        # Car box outside the space
        car_boxes = [(50, 200, 150, 300)]  # Car on the left
        space_x1, space_x2 = 250, 450  # Space on the right
        
        is_occupied = check_space_occupied(space_x1, space_x2, car_boxes)
        self.assertFalse(is_occupied, "Space should be empty when car is outside")
    
    def test_draw_mark(self):
        """Test drawing marks on image"""
        if not MARKING_AVAILABLE:
            self.skipTest("marking module not available")
        
        test_img = self.test_image.copy()
        original_sum = test_img.sum()
        
        # Draw a check mark
        draw_mark(test_img, 320, 240, 'check', size=30)
        
        # Image should be modified
        self.assertNotEqual(test_img.sum(), original_sum, "Image should be modified after drawing mark")
        
        # Draw an X
        test_img2 = self.test_image.copy()
        draw_mark(test_img2, 320, 240, 'x', size=30)
        
        # Image should be modified
        self.assertNotEqual(test_img2.sum(), original_sum, "Image should be modified after drawing X")


class TestCarDetection(unittest.TestCase):
    """Test car detection functionality"""
    
    def setUp(self):
        """Set up test image"""
        self.test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        self.test_image[:] = (50, 50, 50)
    
    def test_vehicle_classes_defined(self):
        """Test that vehicle classes are properly defined"""
        if not CARDETECTION_AVAILABLE:
            self.skipTest("carDetection module not available")
        
        # Vehicle classes should be a list
        self.assertIsInstance(VEHICLE_CLASSES, list)
        self.assertGreater(len(VEHICLE_CLASSES), 0)
        
        # Should include common vehicle classes
        # COCO: car=2, motorcycle=3, bus=5, truck=7
        self.assertIn(2, VEHICLE_CLASSES)  # car
    
    def test_get_shared_model(self):
        """Test getting shared model"""
        if not CARDETECTION_AVAILABLE:
            self.skipTest("carDetection module not available")
        
        model = get_shared_model()
        
        # Model should be None if YOLO not available, or a model object if available
        if YOLO_AVAILABLE:
            self.assertIsNotNone(model, "Model should be loaded if YOLO is available")
        else:
            # If YOLO not available, model might be None
            pass
    
    def test_detect_cars_with_mock_image(self):
        """Test car detection with a test image"""
        if not CARDETECTION_AVAILABLE:
            self.skipTest("carDetection module not available")
        
        if not YOLO_AVAILABLE:
            self.skipTest("YOLO not available - skipping detection test")
        
        model = get_shared_model()
        if model is None:
            self.skipTest("Could not load YOLO model")
        
        # Test detection (may not find cars in blank image, but should not crash)
        try:
            car_boxes = detect_cars_yolo_from_image(self.test_image, model)
            # Should return a list
            self.assertIsInstance(car_boxes, list)
        except Exception as e:
            self.fail(f"detect_cars_yolo_from_image raised exception: {e}")


class TestImageProcessing(unittest.TestCase):
    """Test image processing pipeline"""
    
    def setUp(self):
        """Create test directories and images"""
        self.test_dir = Path("test_images")
        self.test_dir.mkdir(exist_ok=True)
        
        # Create a test image
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        test_image[:] = (100, 100, 100)
        self.test_image_path = self.test_dir / "test_image.jpg"
        cv2.imwrite(str(self.test_image_path), test_image)
    
    def tearDown(self):
        """Clean up test files"""
        if self.test_image_path.exists():
            self.test_image_path.unlink()
        if self.test_dir.exists() and not any(self.test_dir.iterdir()):
            self.test_dir.rmdir()
    
    def test_mark_parking_spaces_with_image(self):
        """Test marking parking spaces on an actual image file"""
        if not MARKING_AVAILABLE:
            self.skipTest("marking module not available")
        
        output_path = self.test_dir / "test_marked.jpg"
        
        try:
            result = mark_parking_spaces(
                self.test_image_path,
                num_spaces=3,
                output_path=output_path,
                model=None  # No model, just test the marking logic
            )
            
            # Should return an image array
            self.assertIsNotNone(result)
            self.assertIsInstance(result, np.ndarray)
            
            # Output file should be created
            if output_path.exists():
                output_path.unlink()
                
        except Exception as e:
            self.fail(f"mark_parking_spaces raised exception: {e}")
    
    def test_process_image_pipeline(self):
        """Test the full image processing pipeline"""
        if not MARKING_AVAILABLE:
            self.skipTest("marking module not available")
        
        try:
            result_path = process_image_pipeline(
                self.test_image_path,
                num_spaces=3
            )
            
            # Should return a path or None
            self.assertIsInstance(result_path, (str, type(None)))
            
            # If path returned, file should exist
            if result_path:
                result_file = Path(result_path)
                if result_file.exists():
                    result_file.unlink()
                    
        except Exception as e:
            self.fail(f"process_image_pipeline raised exception: {e}")


class TestIntegration(unittest.TestCase):
    """Integration tests for the full system"""
    
    def test_module_imports(self):
        """Test that all modules can be imported"""
        modules = []
        
        try:
            import carDetection
            modules.append("carDetection")
        except ImportError:
            pass
        
        try:
            import marking
            modules.append("marking")
        except ImportError:
            pass
        
        try:
            import frontend
            modules.append("frontend")
        except ImportError:
            pass
        
        try:
            import pictures
            modules.append("pictures")
        except ImportError:
            pass
        
        # At least some modules should be importable
        self.assertGreater(len(modules), 0, "At least one module should be importable")
        print(f"\n✓ Successfully imported modules: {', '.join(modules)}")
    
    def test_directory_structure(self):
        """Test that required directories exist or can be created"""
        directories = [
            Path("pictures"),
            Path("marked_spaces"),
            Path("detected_cars")
        ]
        
        for directory in directories:
            directory.mkdir(exist_ok=True)
            self.assertTrue(directory.exists() or directory.parent.exists(),
                          f"Directory {directory} should exist or be creatable")
    
    def test_image_file_handling(self):
        """Test that image files can be read and written"""
        test_dir = Path("test_images")
        test_dir.mkdir(exist_ok=True)
        
        # Create test image
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        test_path = test_dir / "test.jpg"
        
        try:
            # Write image
            cv2.imwrite(str(test_path), test_image)
            self.assertTrue(test_path.exists(), "Test image should be created")
            
            # Read image
            read_image = cv2.imread(str(test_path))
            self.assertIsNotNone(read_image, "Test image should be readable")
            self.assertEqual(read_image.shape, test_image.shape, "Read image should match original")
            
            # Cleanup
            test_path.unlink()
            
        except Exception as e:
            self.fail(f"Image file handling failed: {e}")
        finally:
            if test_dir.exists() and not any(test_dir.iterdir()):
                test_dir.rmdir()


def run_tests():
    """Run all tests and print summary"""
    print("=" * 70)
    print("AI Parking System - Test Suite")
    print("=" * 70)
    print()
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestParkingSpaceLogic))
    suite.addTests(loader.loadTestsFromTestCase(TestCarDetection))
    suite.addTests(loader.loadTestsFromTestCase(TestImageProcessing))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print()
    print("=" * 70)
    print("Test Summary")
    print("=" * 70)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    
    if result.failures:
        print("\nFailures:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback.split(chr(10))[-2]}")
    
    if result.errors:
        print("\nErrors:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback.split(chr(10))[-2]}")
    
    print("=" * 70)
    
    # Return success status
    return len(result.failures) == 0 and len(result.errors) == 0


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)

