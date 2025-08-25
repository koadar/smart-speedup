"""
Tests for motion detection algorithms.
"""

import pytest
import numpy as np
import cv2
from app.pipeline.vision.motion import MotionDetector, detect_static_slide
from app.pipeline.schemas import MotionFeatures


class TestMotionDetector:
    
    def test_initialization(self):
        detector = MotionDetector()
        assert detector.edge_weight == 0.5
        assert detector.ssim_weight == 0.3
        assert detector.flow_weight == 0.2
        assert detector.prev_frame is None
    
    def test_first_frame_no_motion(self):
        detector = MotionDetector()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        features = detector.analyze_frame(frame, 0.0)
        
        assert features.timestamp == 0.0
        assert features.edge_activity == 0.0
        assert features.ssim_change == 0.0
        assert features.optical_flow_magnitude == 0.0
        assert features.combined_motion == 0.0
    
    def test_motion_between_frames(self):
        detector = MotionDetector()
        
        # First frame: black
        frame1 = np.zeros((100, 100, 3), dtype=np.uint8)
        features1 = detector.analyze_frame(frame1, 0.0)
        
        # Second frame: add some content
        frame2 = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(frame2, (25, 25), (75, 75), (255, 255, 255), -1)
        features2 = detector.analyze_frame(frame2, 1.0)
        
        # Should detect motion
        assert features2.edge_activity > 0
        assert features2.combined_motion > 0
    
    def test_writing_simulation(self):
        """Simulate writing by progressively adding content."""
        detector = MotionDetector()
        
        # Start with blank "whiteboard"
        frame = np.ones((200, 300, 3), dtype=np.uint8) * 255
        detector.analyze_frame(frame, 0.0)
        
        motion_values = []
        
        # Simulate writing by adding lines
        for i in range(5):
            # Add a line (simulating pen stroke)
            y = 50 + i * 20
            cv2.line(frame, (50, y), (250, y), (0, 0, 0), 2)
            
            features = detector.analyze_frame(frame, float(i + 1))
            motion_values.append(features.combined_motion)
        
        # Motion should be detected during writing
        assert any(m > 0.01 for m in motion_values)


class TestStaticSlideDetection:
    
    def test_static_slide_detection(self):
        # Create motion history with low motion
        motion_history = [
            MotionFeatures(i * 0.1, 0.001, 0.001, 0.0, 0.001)
            for i in range(50)  # 5 seconds at 10fps
        ]
        
        # High OCR area (lots of text)
        ocr_area_history = [0.9] * 50
        
        is_static = detect_static_slide(
            motion_history, 
            ocr_area_history,
            duration_threshold=3.0,
            area_threshold=0.8,
            motion_threshold=0.02
        )
        
        assert is_static
    
    def test_not_static_slide_high_motion(self):
        # Create motion history with high motion
        motion_history = [
            MotionFeatures(i * 0.1, 0.1, 0.1, 0.0, 0.1)
            for i in range(50)
        ]
        
        # High OCR area
        ocr_area_history = [0.9] * 50
        
        is_static = detect_static_slide(
            motion_history,
            ocr_area_history,
            duration_threshold=3.0,
            area_threshold=0.8,
            motion_threshold=0.02
        )
        
        assert not is_static
    
    def test_not_static_slide_low_ocr(self):
        # Low motion
        motion_history = [
            MotionFeatures(i * 0.1, 0.001, 0.001, 0.0, 0.001)
            for i in range(50)
        ]
        
        # Low OCR area (little text)
        ocr_area_history = [0.1] * 50
        
        is_static = detect_static_slide(
            motion_history,
            ocr_area_history,
            duration_threshold=3.0,
            area_threshold=0.8,
            motion_threshold=0.02
        )
        
        assert not is_static


if __name__ == "__main__":
    pytest.main([__file__])




