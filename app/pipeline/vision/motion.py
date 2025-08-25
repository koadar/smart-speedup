"""
Motion detection algorithms for writing activity.
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import Optional
from dataclasses import dataclass

from ..schemas import MotionFeatures


@dataclass
class MotionDetector:
    """Multi-modal motion detector for writing activity."""
    
    edge_weight: float = 0.5
    ssim_weight: float = 0.3
    flow_weight: float = 0.2
    ema_alpha: float = 0.3
    
    def __post_init__(self):
        self.prev_frame: Optional[np.ndarray] = None
        self.prev_edges: Optional[np.ndarray] = None
        self.prev_motion_ema: float = 0.0
    
    def analyze_frame(self, frame: np.ndarray, timestamp: float) -> MotionFeatures:
        """Analyze motion in a single frame using multiple techniques."""
        
        # Convert to grayscale if needed
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()
        
        # Initialize features
        edge_activity = 0.0
        ssim_change = 0.0
        optical_flow_magnitude = 0.0
        
        if self.prev_frame is not None:
            # Edge-based motion (Canny edge differences)
            edge_activity = self._compute_edge_activity(gray)
            
            # SSIM-based change detection
            ssim_change = self._compute_ssim_change(gray, self.prev_frame)
            
            # Optical flow magnitude
            optical_flow_magnitude = self._compute_optical_flow(gray, self.prev_frame)
        
        # Combine motion features
        combined_motion = (
            self.edge_weight * edge_activity +
            self.ssim_weight * ssim_change +
            self.flow_weight * optical_flow_magnitude
        )
        
        # Apply EMA smoothing
        self.prev_motion_ema = (
            self.ema_alpha * combined_motion + 
            (1 - self.ema_alpha) * self.prev_motion_ema
        )
        
        # Update state
        self.prev_frame = gray.copy()
        
        return MotionFeatures(
            timestamp=timestamp,
            edge_activity=edge_activity,
            ssim_change=ssim_change,
            optical_flow_magnitude=optical_flow_magnitude,
            combined_motion=self.prev_motion_ema
        )
    
    def _compute_edge_activity(self, gray: np.ndarray) -> float:
        """Compute edge-based activity using Canny edges."""
        edges = cv2.Canny(gray, 50, 150)
        
        if self.prev_edges is None or self.prev_edges.shape != edges.shape:
            self.prev_edges = edges
            return 0.0
        
        # Compute difference in edges
        diff = cv2.absdiff(edges, self.prev_edges)
        self.prev_edges = edges
        
        # Normalize by image size
        change_ratio = float(np.count_nonzero(diff)) / float(edges.size)
        return change_ratio
    
    def _compute_ssim_change(self, current: np.ndarray, previous: np.ndarray) -> float:
        """Compute structural similarity change."""
        try:
            from skimage.metrics import structural_similarity as ssim
            
            # Resize if shapes don't match
            if current.shape != previous.shape:
                min_h = min(current.shape[0], previous.shape[0])
                min_w = min(current.shape[1], previous.shape[1])
                current = current[:min_h, :min_w]
                previous = previous[:min_h, :min_w]
            
            # Compute SSIM
            ssim_score = ssim(current, previous, data_range=255)
            
            # Convert to change metric (1 - ssim, so higher = more change)
            return max(0.0, 1.0 - ssim_score)
            
        except ImportError:
            # Fallback: use mean squared error
            if current.shape != previous.shape:
                min_h = min(current.shape[0], previous.shape[0])
                min_w = min(current.shape[1], previous.shape[1])
                current = current[:min_h, :min_w]
                previous = previous[:min_h, :min_w]
            
            mse = np.mean((current.astype(float) - previous.astype(float)) ** 2)
            return min(1.0, mse / (255.0 ** 2))  # Normalize to 0-1
    
    def _compute_optical_flow(self, current: np.ndarray, previous: np.ndarray) -> float:
        """Compute dense optical flow magnitude."""
        try:
            # Resize if shapes don't match
            if current.shape != previous.shape:
                min_h = min(current.shape[0], previous.shape[0])
                min_w = min(current.shape[1], previous.shape[1])
                current = current[:min_h, :min_w]
                previous = previous[:min_h, :min_w]
            
            # Compute optical flow using Farneback method
            flow = cv2.calcOpticalFlowPyrLK(
                previous, current, None, None
            )
            
            if flow is not None and len(flow) == 4:
                # Extract flow vectors
                p0, p1, status, error = flow
                
                if p0 is not None and p1 is not None and status is not None:
                    # Filter good points
                    good_p0 = p0[status == 1]
                    good_p1 = p1[status == 1]
                    
                    if len(good_p0) > 0:
                        # Compute flow magnitude
                        flow_vectors = good_p1 - good_p0
                        magnitudes = np.sqrt(flow_vectors[:, 0]**2 + flow_vectors[:, 1]**2)
                        return float(np.mean(magnitudes)) / 100.0  # Normalize
            
            # Fallback: dense optical flow
            flow = cv2.calcOpticalFlowPyrLK(previous, current)
            if flow is not None:
                magnitude = cv2.split(cv2.cartToPolar(flow[..., 0], flow[..., 1]))[0]
                return float(np.mean(magnitude)) / 100.0  # Normalize
                
        except Exception:
            pass
        
        return 0.0


def detect_static_slide(
    motion_history: list[MotionFeatures],
    ocr_area_history: list[float],
    duration_threshold: float = 3.0,
    area_threshold: float = 0.8,
    motion_threshold: float = 0.02
) -> bool:
    """
    Detect if content appears to be a static slide with high OCR area but low motion.
    """
    if len(motion_history) < 10 or len(ocr_area_history) < 10:
        return False
    
    # Check if we have enough duration
    time_span = motion_history[-1].timestamp - motion_history[0].timestamp
    if time_span < duration_threshold:
        return False
    
    # Check if OCR area is consistently high
    avg_ocr_area = sum(ocr_area_history) / len(ocr_area_history)
    if avg_ocr_area < area_threshold:
        return False
    
    # Check if motion is consistently low
    avg_motion = sum(m.combined_motion for m in motion_history) / len(motion_history)
    if avg_motion > motion_threshold:
        return False
    
    return True

