"""
Enhanced writing detector with EMA smoothing, hysteresis, and adaptive sampling.
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import List, Optional, Callable, Dict, Any

from ..schemas import WritingBlock, OCRResult, MotionFeatures, PipelineConfig, DetectionRegion
from ..io import TempManager
from .motion import MotionDetector
from .ocr import extract_text_from_video
from .preprocessing import detect_board_roi, downscale_frame


class WritingDetector:
    """
    Enhanced writing detector with:
    - EMA smoothing on hybrid signal
    - Hysteresis (separate start/stop thresholds)
    - Adaptive OCR sampling
    - Motion + OCR fusion
    - ROI detection
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.motion_detector = MotionDetector(
            edge_weight=config.edge_weight,
            ssim_weight=config.ssim_weight,
            ema_alpha=config.ema_alpha
        )
        
        # Hysteresis state
        self.hybrid_ema = 0.0
        self.in_writing_block = False
        self.block_start_time: Optional[float] = None
        self.stability_start_time: Optional[float] = None
        self.stability_values: List[float] = []
        
        # ROI state
        self.roi: Optional[DetectionRegion] = None
        self.roi_detected = False
    
    def detect_writing_blocks(
        self,
        video_path: str,
        temp_manager: TempManager,
        progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None
    ) -> tuple[List[WritingBlock], List[OCRResult], List[MotionFeatures]]:
        """
        Detect writing blocks using enhanced multi-modal approach.
        
        Returns:
            (writing_blocks, ocr_results, motion_history)
        """
        
        # Detect ROI once if enabled
        if self.config.roi_detection and not self.roi_detected:
            if progress_callback:
                progress_callback("detector.roi_start", {})
            
            from ..io import probe_video
            video_info = probe_video(video_path)
            self.roi = detect_board_roi(video_path, video_info)
            self.roi_detected = True
            
            if progress_callback:
                progress_callback("detector.roi_done", {
                    "roi_detected": self.roi is not None,
                    "roi": self.roi.__dict__ if self.roi else None
                })
        
        # Extract OCR with adaptive sampling
        if progress_callback:
            progress_callback("detector.ocr_start", {})
        
        ocr_results = extract_text_from_video(
            video_path, self.config, temp_manager, self.roi, progress_callback
        )
        
        # Process video for motion and hybrid signal
        if progress_callback:
            progress_callback("detector.motion_start", {})
        
        writing_blocks, motion_history = self._process_video_frames(
            video_path, ocr_results, progress_callback
        )
        
        if progress_callback:
            progress_callback("detector.done", {
                "writing_blocks": len(writing_blocks),
                "motion_frames": len(motion_history),
                "ocr_results": len(ocr_results)
            })
        
        return writing_blocks, ocr_results, motion_history
    
    def _process_video_frames(
        self,
        video_path: str,
        ocr_results: List[OCRResult],
        progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None
    ) -> tuple[List[WritingBlock], List[MotionFeatures]]:
        """Process video frames for motion detection and block boundaries."""
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        
        # Create OCR lookup for timestamps
        ocr_lookup = {r.timestamp: r for r in ocr_results}
        
        writing_blocks = []
        motion_history = []
        frame_idx = 0
        
        # Sampling: process every N frames for motion analysis
        motion_step = max(int(round(fps / self.config.fps_ocr_base)), 1)
        
        while True:
            ret = cap.grab()
            if not ret:
                break
            
            if frame_idx % motion_step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                
                # Downscale for faster processing
                if self.config.downscale_width > 0:
                    frame = downscale_frame(frame, self.config.downscale_width)
                
                # Crop to ROI if available
                if self.roi:
                    frame = frame[
                        self.roi.y:self.roi.y + self.roi.height,
                        self.roi.x:self.roi.x + self.roi.width
                    ]
                
                # Analyze motion
                motion_features = self.motion_detector.analyze_frame(frame, timestamp)
                motion_history.append(motion_features)
                
                # Get OCR area for this timestamp (or nearest)
                ocr_area = self._get_ocr_area_for_timestamp(timestamp, ocr_lookup)
                
                # Compute hybrid signal and detect blocks
                blocks_update = self._update_block_detection(
                    timestamp, motion_features, ocr_area
                )
                
                if blocks_update:
                    writing_blocks.extend(blocks_update)
                
                if progress_callback and frame_idx % (motion_step * 100) == 0:
                    progress_callback("detector.motion_frame", {
                        "timestamp": timestamp,
                        "motion": motion_features.combined_motion,
                        "ocr_area": ocr_area,
                        "blocks": len(writing_blocks)
                    })
            
            frame_idx += 1
        
        cap.release()
        
        # Finalize any remaining block
        if self.in_writing_block and self.block_start_time is not None:
            final_timestamp = motion_history[-1].timestamp if motion_history else 0.0
            if final_timestamp - self.block_start_time >= self.config.min_write_duration:
                writing_blocks.append(WritingBlock(
                    start=self.block_start_time,
                    end=final_timestamp,
                    confidence=0.8,
                    trigger_growth=0.0,
                    stability_duration=0.0
                ))
        
        return writing_blocks, motion_history
    
    def _get_ocr_area_for_timestamp(
        self, 
        timestamp: float, 
        ocr_lookup: Dict[float, OCRResult]
    ) -> float:
        """Get OCR area for a timestamp, using nearest neighbor if needed."""
        # Direct lookup
        if timestamp in ocr_lookup:
            return ocr_lookup[timestamp].area_normalized
        
        # Find nearest timestamp within reasonable window
        best_time = None
        best_distance = float('inf')
        
        for ocr_time in ocr_lookup.keys():
            distance = abs(timestamp - ocr_time)
            if distance < best_distance and distance <= 1.0:  # Within 1 second
                best_distance = distance
                best_time = ocr_time
        
        return ocr_lookup[best_time].area_normalized if best_time else 0.0
    
    def _update_block_detection(
        self,
        timestamp: float,
        motion_features: MotionFeatures,
        ocr_area: float
    ) -> List[WritingBlock]:
        """Update block detection state with hysteresis and EMA."""
        
        # Compute hybrid signal: max of OCR area and weighted motion
        raw_hybrid = max(
            ocr_area,
            self.config.edge_weight * motion_features.edge_activity +
            self.config.ssim_weight * motion_features.ssim_change
        )
        
        # Apply EMA smoothing
        self.hybrid_ema = (
            self.config.ema_alpha * raw_hybrid +
            (1 - self.config.ema_alpha) * self.hybrid_ema
        )
        
        blocks_created = []
        
        # Hysteresis: different thresholds for start vs stop
        start_threshold = self.config.text_growth_start
        stop_threshold = self.config.text_growth_stop
        
        if not self.in_writing_block:
            # Check for block start
            if self.hybrid_ema > start_threshold and raw_hybrid > 0.01:
                self.in_writing_block = True
                self.block_start_time = timestamp
                self.stability_start_time = None
                self.stability_values = []
                
        else:
            # In writing block: check for stability (end condition)
            self.stability_values.append(self.hybrid_ema)
            
            # Use rolling variance instead of single-frame delta
            if len(self.stability_values) >= 5:  # Need at least 5 samples
                recent_values = self.stability_values[-5:]
                variance = np.var(recent_values)
                
                if variance < self.config.stability_variance_thresh:
                    if self.stability_start_time is None:
                        self.stability_start_time = timestamp
                    elif (timestamp - self.stability_start_time) >= self.config.stability_min_duration:
                        # End the block
                        if self.block_start_time is not None:
                            duration = timestamp - self.block_start_time
                            if duration >= self.config.min_write_duration:
                                
                                growth = self._compute_growth_metric()
                                stability_duration = timestamp - self.stability_start_time
                                
                                blocks_created.append(WritingBlock(
                                    start=self.block_start_time,
                                    end=timestamp,
                                    confidence=min(1.0, self.hybrid_ema / start_threshold),
                                    trigger_growth=growth,
                                    stability_duration=stability_duration
                                ))
                        
                        # Reset state
                        self.in_writing_block = False
                        self.block_start_time = None
                        self.stability_start_time = None
                        self.stability_values = []
                else:
                    # Reset stability if variance is too high
                    self.stability_start_time = None
                    
                # Keep only recent values for efficiency
                if len(self.stability_values) > 10:
                    self.stability_values = self.stability_values[-10:]
        
        return blocks_created
    
    def _compute_growth_metric(self) -> float:
        """Compute growth metric from recent stability values."""
        if len(self.stability_values) < 2:
            return 0.0
        
        initial = self.stability_values[0]
        recent = np.mean(self.stability_values[-3:])
        
        if initial < 1e-6:
            return 0.0
        
        return (recent - initial) / initial

