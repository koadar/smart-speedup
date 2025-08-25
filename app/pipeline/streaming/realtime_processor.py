"""
Real-time video processing for live streaming and instant feedback.
"""

from __future__ import annotations

import asyncio
import cv2
import numpy as np
import threading
import time
from collections import deque
from typing import AsyncGenerator, Callable, Dict, List, Optional, Any
from dataclasses import dataclass, field

from ..schemas import PipelineConfig, MotionFeatures
from ..vision.motion import MotionDetector
from ..vision.writing_detector import WritingDetector


@dataclass
class StreamingStats:
    """Real-time streaming statistics."""
    frames_processed: int = 0
    fps: float = 0.0
    processing_time_ms: float = 0.0
    writing_detected: bool = False
    current_speed: float = 1.0
    buffer_size: int = 0
    dropped_frames: int = 0


@dataclass
class RealtimeSegment:
    """Real-time segment for immediate speed adjustment."""
    start_time: float
    current_time: float
    speed_multiplier: float
    reason: str
    confidence: float
    writing_activity: float
    motion_level: float
    is_active: bool = True


class RealtimeProcessor:
    """
    Real-time video processor for live streaming scenarios.
    
    Features:
    - Low-latency processing (< 100ms)
    - Adaptive frame skipping
    - Sliding window analysis
    - Immediate speed decisions
    - WebRTC-ready output
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.motion_detector = MotionDetector()
        self.writing_detector = None  # Initialized when streaming starts
        
        # Real-time buffers
        self.frame_buffer = deque(maxlen=30)  # 1 second at 30fps
        self.motion_buffer = deque(maxlen=60)  # 2 seconds of motion data
        self.speed_history = deque(maxlen=10)  # Recent speed decisions
        
        # State tracking
        self.current_segment: Optional[RealtimeSegment] = None
        self.stats = StreamingStats()
        self.is_streaming = False
        self.last_process_time = 0.0
        
        # Threading
        self.process_thread: Optional[threading.Thread] = None
        self.frame_queue = asyncio.Queue(maxsize=5)
        
        # Callbacks
        self.on_speed_change: Optional[Callable[[float, str], None]] = None
        self.on_stats_update: Optional[Callable[[StreamingStats], None]] = None
    
    async def start_streaming(
        self, 
        video_source: Any,  # cv2.VideoCapture or camera index
        target_fps: int = 30
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Start real-time processing of video stream.
        
        Args:
            video_source: Video capture source
            target_fps: Target processing FPS
        
        Yields:
            Stream of processing results
        """
        self.is_streaming = True
        self.stats = StreamingStats()
        
        # Initialize writing detector for streaming
        self.writing_detector = WritingDetector(self.config)
        
        try:
            if isinstance(video_source, int):
                cap = cv2.VideoCapture(video_source)
            else:
                cap = video_source
            
            if not cap.isOpened():
                raise RuntimeError("Could not open video source")
            
            frame_interval = 1.0 / target_fps
            last_frame_time = time.time()
            
            while self.is_streaming:
                current_time = time.time()
                
                # Maintain target FPS
                if current_time - last_frame_time < frame_interval:
                    await asyncio.sleep(0.001)  # Small sleep to prevent busy waiting
                    continue
                
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                try:
                    result = await self._process_frame_realtime(frame, current_time)
                    
                    # Update statistics
                    self._update_stats(current_time - last_frame_time)
                    
                    yield result
                    
                except Exception as e:
                    print(f"Frame processing error: {e}")
                    self.stats.dropped_frames += 1
                
                last_frame_time = current_time
            
        finally:
            if cap:
                cap.release()
            self.is_streaming = False
    
    async def _process_frame_realtime(
        self, 
        frame: np.ndarray, 
        timestamp: float
    ) -> Dict[str, Any]:
        """Process a single frame in real-time."""
        
        process_start = time.time()
        
        # Add frame to buffer
        self.frame_buffer.append((frame, timestamp))
        
        # Adaptive processing - skip frames if falling behind
        if len(self.frame_buffer) > 20:  # Buffer getting full
            # Process every 2nd frame
            if self.stats.frames_processed % 2 != 0:
                return self._create_skip_result(timestamp)
        
        # Motion analysis
        motion_features = self.motion_detector.analyze_frame(frame, timestamp)
        self.motion_buffer.append(motion_features)
        
        # Writing detection (simplified for real-time)
        writing_activity = self._detect_writing_realtime(frame, motion_features)
        
        # Speed decision
        speed_decision = self._make_realtime_speed_decision(
            writing_activity, motion_features, timestamp
        )
        
        # Update current segment
        self._update_current_segment(speed_decision, timestamp)
        
        process_time = (time.time() - process_start) * 1000  # ms
        
        return {
            'timestamp': timestamp,
            'speed_multiplier': speed_decision['speed'],
            'reason': speed_decision['reason'],
            'confidence': speed_decision['confidence'],
            'writing_activity': writing_activity,
            'motion_level': motion_features.combined_motion,
            'processing_time_ms': process_time,
            'stats': self.stats,
            'segment': self.current_segment
        }
    
    def _detect_writing_realtime(
        self, 
        frame: np.ndarray, 
        motion_features: MotionFeatures
    ) -> float:
        """
        Simplified writing detection for real-time processing.
        Uses motion + basic OCR on reduced resolution.
        """
        
        # Quick motion-based estimate
        motion_score = motion_features.combined_motion
        
        # Downsample for faster OCR (every 10th frame)
        if self.stats.frames_processed % 10 == 0:
            try:
                # Resize to 1/4 size for speed
                small_frame = cv2.resize(frame, None, fx=0.25, fy=0.25)
                
                # Simple text area detection using contours
                gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
                binary = cv2.adaptiveThreshold(
                    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
                )
                
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                text_area = 0
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if 50 < area < 5000:  # Filter noise and very large areas
                        text_area += area
                
                # Normalize by frame area
                total_area = small_frame.shape[0] * small_frame.shape[1]
                text_ratio = text_area / total_area
                
                # Cache result for next few frames
                self._cached_text_ratio = text_ratio
                
            except Exception:
                text_ratio = getattr(self, '_cached_text_ratio', 0.0)
        else:
            text_ratio = getattr(self, '_cached_text_ratio', 0.0)
        
        # Combine motion and text area
        writing_activity = max(motion_score, text_ratio * 2.0)  # Weight text area higher
        
        return min(1.0, writing_activity)
    
    def _make_realtime_speed_decision(
        self, 
        writing_activity: float,
        motion_features: MotionFeatures,
        timestamp: float
    ) -> Dict[str, Any]:
        """Make immediate speed decision for real-time processing."""
        
        # Get recent motion trend
        if len(self.motion_buffer) > 5:
            recent_motion = [m.combined_motion for m in list(self.motion_buffer)[-5:]]
            motion_trend = np.mean(recent_motion)
        else:
            motion_trend = motion_features.combined_motion
        
        # Simple decision logic optimized for speed
        confidence = 0.8
        
        if writing_activity > 0.7 and motion_trend > 0.1:
            # High writing activity
            speed = 1.0
            reason = "realtime_high_writing"
            
        elif writing_activity > 0.3 and motion_trend > 0.05:
            # Moderate writing activity
            speed = 1.5
            reason = "realtime_moderate_writing"
            confidence = 0.6
            
        elif motion_trend < 0.02:
            # Very low motion - likely static content
            speed = min(2.5, self.config.max_speed)
            reason = "realtime_static_content"
            
        elif writing_activity < 0.1:
            # No writing detected
            speed = min(2.0, self.config.max_speed)
            reason = "realtime_no_writing"
            
        else:
            # Default case
            speed = 1.0
            reason = "realtime_default"
            confidence = 0.5
        
        # Smooth speed changes
        if self.speed_history:
            recent_speeds = list(self.speed_history)
            avg_recent_speed = np.mean(recent_speeds)
            
            # Don't change speed too drastically
            if abs(speed - avg_recent_speed) > 0.5:
                speed = avg_recent_speed + 0.3 * (speed - avg_recent_speed)
                reason += "_smoothed"
        
        self.speed_history.append(speed)
        
        return {
            'speed': speed,
            'reason': reason,
            'confidence': confidence
        }
    
    def _update_current_segment(
        self, 
        speed_decision: Dict[str, Any], 
        timestamp: float
    ):
        """Update the current real-time segment."""
        
        new_speed = speed_decision['speed']
        
        if (self.current_segment is None or 
            abs(self.current_segment.speed_multiplier - new_speed) > 0.2):
            
            # End current segment
            if self.current_segment:
                self.current_segment.is_active = False
            
            # Start new segment
            self.current_segment = RealtimeSegment(
                start_time=timestamp,
                current_time=timestamp,
                speed_multiplier=new_speed,
                reason=speed_decision['reason'],
                confidence=speed_decision['confidence'],
                writing_activity=0.0,  # Updated separately
                motion_level=0.0  # Updated separately
            )
            
            # Notify callback
            if self.on_speed_change:
                self.on_speed_change(new_speed, speed_decision['reason'])
        else:
            # Update existing segment
            self.current_segment.current_time = timestamp
    
    def _update_stats(self, frame_interval: float):
        """Update streaming statistics."""
        self.stats.frames_processed += 1
        
        # Calculate FPS
        if self.stats.frames_processed > 1:
            self.stats.fps = 0.9 * self.stats.fps + 0.1 * (1.0 / frame_interval)
        else:
            self.stats.fps = 1.0 / frame_interval
        
        # Update other stats
        self.stats.buffer_size = len(self.frame_buffer)
        
        if self.current_segment:
            self.stats.current_speed = self.current_segment.speed_multiplier
            self.stats.writing_detected = self.current_segment.speed_multiplier == 1.0
        
        # Notify callback
        if self.on_stats_update:
            self.on_stats_update(self.stats)
    
    def _create_skip_result(self, timestamp: float) -> Dict[str, Any]:
        """Create result for skipped frame."""
        return {
            'timestamp': timestamp,
            'speed_multiplier': self.stats.current_speed,
            'reason': 'frame_skipped',
            'confidence': 0.0,
            'writing_activity': 0.0,
            'motion_level': 0.0,
            'processing_time_ms': 0.0,
            'stats': self.stats,
            'segment': self.current_segment,
            'skipped': True
        }
    
    def stop_streaming(self):
        """Stop real-time processing."""
        self.is_streaming = False
        
        if self.current_segment:
            self.current_segment.is_active = False
    
    def get_current_stats(self) -> StreamingStats:
        """Get current streaming statistics."""
        return self.stats
    
    def set_callbacks(
        self,
        on_speed_change: Optional[Callable[[float, str], None]] = None,
        on_stats_update: Optional[Callable[[StreamingStats], None]] = None
    ):
        """Set callback functions for real-time events."""
        self.on_speed_change = on_speed_change
        self.on_stats_update = on_stats_update


class StreamingBuffer:
    """
    Circular buffer for efficient real-time video processing.
    Manages memory usage and provides fast access to recent frames.
    """
    
    def __init__(self, max_size: int = 60):  # 2 seconds at 30fps
        self.buffer = [None] * max_size
        self.timestamps = [0.0] * max_size
        self.current_index = 0
        self.size = 0
        self.max_size = max_size
    
    def add_frame(self, frame: np.ndarray, timestamp: float):
        """Add frame to circular buffer."""
        self.buffer[self.current_index] = frame.copy()
        self.timestamps[self.current_index] = timestamp
        
        self.current_index = (self.current_index + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
    
    def get_recent_frames(self, count: int) -> List[tuple[np.ndarray, float]]:
        """Get the most recent N frames."""
        if count > self.size:
            count = self.size
        
        frames = []
        for i in range(count):
            idx = (self.current_index - 1 - i) % self.max_size
            if self.buffer[idx] is not None:
                frames.append((self.buffer[idx], self.timestamps[idx]))
        
        return frames[::-1]  # Reverse to get chronological order
    
    def get_frames_in_window(self, start_time: float, end_time: float) -> List[tuple[np.ndarray, float]]:
        """Get frames within a time window."""
        frames = []
        
        for i in range(self.size):
            idx = (self.current_index - 1 - i) % self.max_size
            timestamp = self.timestamps[idx]
            
            if start_time <= timestamp <= end_time:
                frames.append((self.buffer[idx], timestamp))
        
        return sorted(frames, key=lambda x: x[1])  # Sort by timestamp




