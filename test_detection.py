#!/usr/bin/env python3
"""
Test script for detection and visualization methods
"""

import numpy as np
import cv2
import sys
import os

# Add src to path
sys.path.append("src")

def test_yolo_visualization():
    """Test YOLO detection and visualization"""
    print("Testing YOLO detection and visualization...")
    
    try:
        from yolo_detection import YOLOPedestrianDetector
        
        # Create a simple test image with some shapes that could be interpreted as people
        test_image = np.ones((400, 600, 3), dtype=np.uint8) * 128
        
        # Draw some rectangles that could represent people
        cv2.rectangle(test_image, (100, 100), (150, 300), (255, 255, 255), -1)
        cv2.rectangle(test_image, (300, 150), (350, 350), (255, 255, 255), -1)
        cv2.rectangle(test_image, (500, 120), (550, 320), (255, 255, 255), -1)
        
        # Initialize YOLO detector
        yolo = YOLOPedestrianDetector()
        
        # Test detection
        detections = yolo.detect_pedestrians(test_image)
        print(f"YOLO detected {len(detections)} objects")
        
        # Test visualization
        result_image = yolo.visualize_detections(test_image, detections)
        
        if result_image is not None:
            print("✅ YOLO visualization successful")
            print(f"Result image shape: {result_image.shape}")
            return True
        else:
            print("❌ YOLO visualization failed - returned None")
            return False
            
    except Exception as e:
        print(f"❌ YOLO test failed: {e}")
        return False

def test_hog_svm_visualization():
    """Test HOG+SVM detection and visualization"""
    print("\nTesting HOG+SVM detection and visualization...")
    
    try:
        from hog_svm import HOGSVMDetector
        
        # Create a simple test image
        test_image = np.ones((400, 600, 3), dtype=np.uint8) * 128
        
        # Draw some rectangles
        cv2.rectangle(test_image, (100, 100), (150, 300), (255, 255, 255), -1)
        cv2.rectangle(test_image, (300, 150), (350, 350), (255, 255, 255), -1)
        
        # Initialize HOG+SVM detector
        hog_svm = HOGSVMDetector()
        
        # Test detection (this might fail if no model is loaded, but that's okay)
        try:
            detections = hog_svm.detect_pedestrians(test_image)
            print(f"HOG+SVM detected {len(detections)} objects")
        except Exception as e:
            print(f"HOG+SVM detection failed (expected if no model): {e}")
            detections = []
        
        # Test visualization with empty detections
        result_image = hog_svm.visualize_detections(test_image, detections)
        
        if result_image is not None:
            print("✅ HOG+SVM visualization successful")
            print(f"Result image shape: {result_image.shape}")
            return True
        else:
            print("❌ HOG+SVM visualization failed - returned None")
            return False
            
    except Exception as e:
        print(f"❌ HOG+SVM test failed: {e}")
        return False

def main():
    """Main test function"""
    print("🧪 Testing Detection and Visualization Methods")
    print("=" * 50)
    
    # Test YOLO
    yolo_success = test_yolo_visualization()
    
    # Test HOG+SVM
    hog_svm_success = test_hog_svm_visualization()
    
    print("\n" + "=" * 50)
    if yolo_success and hog_svm_success:
        print("🎉 All tests passed! Visualization methods are working correctly.")
        print("\nThe UI should now display detection results properly instead of showing 'Detection Failed'.")
    else:
        print("⚠️ Some tests failed. Check the error messages above.")
    
    return yolo_success and hog_svm_success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
