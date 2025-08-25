"""
Image preprocessing for OCR and motion detection.
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import Optional, Tuple

from ..schemas import DetectionRegion, VideoInfo


def preprocess_for_ocr(
    image: np.ndarray, 
    upscale_factor: float = 1.6,
    roi: Optional[DetectionRegion] = None
) -> np.ndarray:
    """
    Preprocess image for better OCR results.
    
    Steps:
    1. Crop to ROI if provided
    2. Upscale for better text resolution
    3. CLAHE contrast enhancement
    4. Bilateral noise reduction
    5. Adaptive thresholding
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Crop to ROI
    if roi:
        gray = gray[roi.y:roi.y + roi.height, roi.x:roi.x + roi.width]
    
    # Upscale for better OCR
    if upscale_factor != 1.0:
        gray = cv2.resize(
            gray, 
            None, 
            fx=upscale_factor, 
            fy=upscale_factor, 
            interpolation=cv2.INTER_CUBIC
        )
    
    # CLAHE contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Bilateral filter for noise reduction while preserving edges
    filtered = cv2.bilateralFilter(enhanced, 5, 50, 50)
    
    # Adaptive thresholding for better text separation
    binary = cv2.adaptiveThreshold(
        filtered,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        9
    )
    
    return binary


def detect_board_roi(
    video_path: str, 
    video_info: VideoInfo,
    sample_frames: int = 10
) -> Optional[DetectionRegion]:
    """
    Detect the main writing/presentation region using multiple frames.
    
    Strategy:
    1. Sample frames throughout the video
    2. Find consistent high-contrast rectangular regions
    3. Use Hough line detection to find board boundaries
    4. Return the most consistent region across frames
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    frame_indices = np.linspace(
        0, 
        video_info.duration * video_info.fps * 0.8,  # Skip last 20%
        sample_frames, 
        dtype=int
    )
    
    candidate_regions = []
    
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        
        if not ret:
            continue
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # Find edges
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Find lines using Hough transform
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=int(min(w, h) * 0.3))
        
        if lines is None:
            continue
        
        # Separate horizontal and vertical lines
        horizontal_lines = []
        vertical_lines = []
        
        for line in lines:
            rho, theta = line[0]
            angle_deg = np.degrees(theta)
            
            if abs(angle_deg) < 10 or abs(angle_deg - 180) < 10:  # Horizontal
                horizontal_lines.append((rho, theta))
            elif abs(angle_deg - 90) < 10:  # Vertical
                vertical_lines.append((rho, theta))
        
        # Find rectangular regions from line intersections
        if len(horizontal_lines) >= 2 and len(vertical_lines) >= 2:
            # Sort lines by position
            horizontal_lines.sort(key=lambda x: x[0])
            vertical_lines.sort(key=lambda x: x[0])
            
            # Take the most prominent lines (strongest response)
            top_line = horizontal_lines[0]
            bottom_line = horizontal_lines[-1]
            left_line = vertical_lines[0]
            right_line = vertical_lines[-1]
            
            # Convert to bounding box
            try:
                # Simplified conversion (more complex intersection math possible)
                y1 = max(0, int(top_line[0] * np.sin(top_line[1])))
                y2 = min(h, int(bottom_line[0] * np.sin(bottom_line[1])))
                x1 = max(0, int(left_line[0] * np.cos(left_line[1])))
                x2 = min(w, int(right_line[0] * np.cos(right_line[1])))
                
                if x2 > x1 and y2 > y1:
                    candidate_regions.append(DetectionRegion(
                        x=x1,
                        y=y1,
                        width=x2 - x1,
                        height=y2 - y1,
                        confidence=len(lines) / (sample_frames * 10)  # Rough confidence
                    ))
            except:
                continue
    
    cap.release()
    
    if not candidate_regions:
        return None
    
    # Find most consistent region (simple clustering by area and position)
    if len(candidate_regions) == 1:
        return candidate_regions[0]
    
    # Take the median region as a reasonable compromise
    candidate_regions.sort(key=lambda r: r.width * r.height)
    median_idx = len(candidate_regions) // 2
    region = candidate_regions[median_idx]
    
    # Ensure minimum size (at least 1/4 of frame)
    min_area = (video_info.width * video_info.height) // 4
    if region.width * region.height < min_area:
        return None
    
    return region


def downscale_frame(frame: np.ndarray, target_width: int) -> np.ndarray:
    """Downscale frame for faster processing while preserving aspect ratio."""
    h, w = frame.shape[:2]
    
    if w <= target_width:
        return frame
    
    scale = target_width / w
    new_width = target_width
    new_height = int(h * scale)
    
    return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)

