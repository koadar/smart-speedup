"""
Gesture and pointer detection for enhanced context understanding.
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False


class GestureType(Enum):
    """Types of detected gestures."""
    POINTING = "pointing"
    WRITING = "writing"
    ERASING = "erasing"
    EXPLAINING = "explaining"
    IDLE = "idle"
    UNKNOWN = "unknown"


@dataclass
class HandLandmark:
    """3D hand landmark with confidence."""
    x: float
    y: float
    z: float
    confidence: float


@dataclass
class GestureResult:
    """Result of gesture detection."""
    gesture_type: GestureType
    confidence: float
    hand_landmarks: List[HandLandmark]
    pointer_direction: Optional[Tuple[float, float]] = None  # (x, y) direction vector
    writing_motion: Optional[float] = None  # Motion intensity for writing
    interaction_area: Optional[Tuple[int, int, int, int]] = None  # Bounding box of interaction


@dataclass
class PointerTrack:
    """Tracking data for pointer/pen movement."""
    timestamp: float
    position: Tuple[float, float]
    velocity: Tuple[float, float]
    acceleration: float
    is_writing: bool


class GestureDetector:
    """
    Advanced gesture and pointer detection using MediaPipe and computer vision.
    
    Features:
    - Hand pose estimation
    - Gesture classification
    - Pointer/pen tracking
    - Writing motion analysis
    - Interaction area detection
    """
    
    def __init__(self):
        self.mp_hands = None
        self.mp_drawing = None
        self.hands_detector = None
        self.is_initialized = False
        
        # Tracking state
        self.previous_landmarks = None
        self.gesture_history = []
        self.pointer_track = []
        self.writing_buffer = []
        
        # Parameters
        self.gesture_confidence_threshold = 0.7
        self.writing_motion_threshold = 0.1
        self.max_track_history = 30  # frames
    
    def initialize(self):
        """Initialize MediaPipe hand detection."""
        if not MEDIAPIPE_AVAILABLE:
            print("Warning: MediaPipe not available, gesture detection disabled")
            self.is_initialized = False
            return
        
        try:
            self.mp_hands = mp.solutions.hands
            self.mp_drawing = mp.solutions.drawing_utils
            
            # Initialize hand detector
            self.hands_detector = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.5
            )
            
            self.is_initialized = True
            
        except Exception as e:
            print(f"Warning: Could not initialize gesture detector: {e}")
            self.is_initialized = False
    
    def detect_gestures(
        self, 
        frame: np.ndarray, 
        timestamp: float
    ) -> List[GestureResult]:
        """
        Detect gestures and hand movements in frame.
        
        Args:
            frame: Input video frame
            timestamp: Frame timestamp
        
        Returns:
            List of detected gestures
        """
        if not self.is_initialized:
            return []
        
        try:
            # Convert frame to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect hands
            results = self.hands_detector.process(rgb_frame)
            
            gestures = []
            
            if results.multi_hand_landmarks:
                for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    # Extract landmarks
                    landmarks = self._extract_hand_landmarks(hand_landmarks, frame.shape)
                    
                    # Classify gesture
                    gesture_result = self._classify_gesture(landmarks, timestamp, frame.shape)
                    
                    # Track pointer movement
                    self._update_pointer_tracking(landmarks, timestamp)
                    
                    gestures.append(gesture_result)
            
            # Update gesture history
            self._update_gesture_history(gestures, timestamp)
            
            return gestures
            
        except Exception as e:
            print(f"Gesture detection error: {e}")
            return []
    
    def _extract_hand_landmarks(
        self, 
        hand_landmarks, 
        frame_shape: Tuple[int, int, int]
    ) -> List[HandLandmark]:
        """Extract normalized hand landmarks."""
        
        height, width = frame_shape[:2]
        landmarks = []
        
        for landmark in hand_landmarks.landmark:
            # Convert normalized coordinates to pixel coordinates
            x = landmark.x * width
            y = landmark.y * height
            z = landmark.z  # Relative depth
            
            landmarks.append(HandLandmark(
                x=x, y=y, z=z, 
                confidence=1.0  # MediaPipe doesn't provide per-landmark confidence
            ))
        
        return landmarks
    
    def _classify_gesture(
        self, 
        landmarks: List[HandLandmark], 
        timestamp: float,
        frame_shape: Tuple[int, int, int]
    ) -> GestureResult:
        """Classify the gesture based on hand landmarks."""
        
        if len(landmarks) < 21:  # MediaPipe hands has 21 landmarks
            return GestureResult(
                gesture_type=GestureType.UNKNOWN,
                confidence=0.0,
                hand_landmarks=landmarks
            )
        
        # Key landmarks (MediaPipe hand landmark indices)
        wrist = landmarks[0]
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]
        
        index_mcp = landmarks[5]  # Index finger base
        middle_mcp = landmarks[9]  # Middle finger base
        
        # Calculate finger extensions
        fingers_up = self._count_fingers_up(landmarks)
        
        # Analyze motion if we have previous landmarks
        motion_intensity = 0.0
        if self.previous_landmarks and len(self.previous_landmarks) == len(landmarks):
            motion_intensity = self._calculate_motion_intensity(landmarks, self.previous_landmarks)
        
        # Gesture classification logic
        gesture_type, confidence = self._determine_gesture_type(
            fingers_up, motion_intensity, landmarks
        )
        
        # Calculate pointer direction for pointing gestures
        pointer_direction = None
        if gesture_type == GestureType.POINTING:
            pointer_direction = self._calculate_pointer_direction(index_tip, wrist)
        
        # Calculate writing motion for writing gestures
        writing_motion = None
        if gesture_type == GestureType.WRITING:
            writing_motion = motion_intensity
        
        # Determine interaction area
        interaction_area = self._calculate_interaction_area(landmarks, frame_shape)
        
        # Store current landmarks for next frame
        self.previous_landmarks = landmarks
        
        return GestureResult(
            gesture_type=gesture_type,
            confidence=confidence,
            hand_landmarks=landmarks,
            pointer_direction=pointer_direction,
            writing_motion=writing_motion,
            interaction_area=interaction_area
        )
    
    def _count_fingers_up(self, landmarks: List[HandLandmark]) -> List[bool]:
        """Count which fingers are extended."""
        
        fingers_up = []
        
        # Thumb (compare x-coordinates for horizontal extension)
        if landmarks[4].x > landmarks[3].x:  # Thumb tip vs thumb IP
            fingers_up.append(True)
        else:
            fingers_up.append(False)
        
        # Other fingers (compare y-coordinates)
        finger_tips = [8, 12, 16, 20]  # Index, middle, ring, pinky tips
        finger_pips = [6, 10, 14, 18]  # Index, middle, ring, pinky PIP joints
        
        for tip, pip in zip(finger_tips, finger_pips):
            if landmarks[tip].y < landmarks[pip].y:  # Tip is above PIP joint
                fingers_up.append(True)
            else:
                fingers_up.append(False)
        
        return fingers_up
    
    def _calculate_motion_intensity(
        self, 
        current_landmarks: List[HandLandmark], 
        previous_landmarks: List[HandLandmark]
    ) -> float:
        """Calculate motion intensity between frames."""
        
        total_motion = 0.0
        
        for curr, prev in zip(current_landmarks, previous_landmarks):
            # Calculate Euclidean distance
            dx = curr.x - prev.x
            dy = curr.y - prev.y
            distance = np.sqrt(dx*dx + dy*dy)
            total_motion += distance
        
        # Normalize by number of landmarks
        avg_motion = total_motion / len(current_landmarks)
        
        return avg_motion
    
    def _determine_gesture_type(
        self, 
        fingers_up: List[bool], 
        motion_intensity: float,
        landmarks: List[HandLandmark]
    ) -> Tuple[GestureType, float]:
        """Determine gesture type based on finger configuration and motion."""
        
        num_fingers_up = sum(fingers_up)
        
        # Pointing gesture: only index finger up
        if fingers_up == [False, True, False, False, False]:
            confidence = 0.9
            return GestureType.POINTING, confidence
        
        # Writing gesture: index and thumb extended with motion
        if (fingers_up[0] and fingers_up[1] and 
            not any(fingers_up[2:]) and 
            motion_intensity > self.writing_motion_threshold):
            confidence = min(0.9, 0.5 + motion_intensity * 2)
            return GestureType.WRITING, confidence
        
        # Erasing gesture: fist with motion
        if (num_fingers_up <= 1 and 
            motion_intensity > self.writing_motion_threshold * 2):
            confidence = min(0.8, 0.4 + motion_intensity * 1.5)
            return GestureType.ERASING, confidence
        
        # Explaining gesture: open hand with moderate motion
        if (num_fingers_up >= 3 and 
            0.05 < motion_intensity < 0.3):
            confidence = 0.7
            return GestureType.EXPLAINING, confidence
        
        # Idle: little to no motion
        if motion_intensity < 0.02:
            confidence = 0.6
            return GestureType.IDLE, confidence
        
        # Default
        return GestureType.UNKNOWN, 0.3
    
    def _calculate_pointer_direction(
        self, 
        index_tip: HandLandmark, 
        wrist: HandLandmark
    ) -> Tuple[float, float]:
        """Calculate pointing direction vector."""
        
        # Vector from wrist to index finger tip
        dx = index_tip.x - wrist.x
        dy = index_tip.y - wrist.y
        
        # Normalize
        length = np.sqrt(dx*dx + dy*dy)
        if length > 0:
            return (dx/length, dy/length)
        else:
            return (0.0, 0.0)
    
    def _calculate_interaction_area(
        self, 
        landmarks: List[HandLandmark], 
        frame_shape: Tuple[int, int, int]
    ) -> Tuple[int, int, int, int]:
        """Calculate bounding box of hand interaction area."""
        
        if not landmarks:
            return (0, 0, 0, 0)
        
        # Find min/max coordinates
        x_coords = [lm.x for lm in landmarks]
        y_coords = [lm.y for lm in landmarks]
        
        min_x = max(0, int(min(x_coords)) - 20)
        min_y = max(0, int(min(y_coords)) - 20)
        max_x = min(frame_shape[1], int(max(x_coords)) + 20)
        max_y = min(frame_shape[0], int(max(y_coords)) + 20)
        
        return (min_x, min_y, max_x, max_y)
    
    def _update_pointer_tracking(self, landmarks: List[HandLandmark], timestamp: float):
        """Update pointer tracking history."""
        
        if not landmarks or len(landmarks) < 8:
            return
        
        # Use index finger tip for tracking
        index_tip = landmarks[8]
        position = (index_tip.x, index_tip.y)
        
        # Calculate velocity
        velocity = (0.0, 0.0)
        acceleration = 0.0
        
        if self.pointer_track:
            last_track = self.pointer_track[-1]
            dt = timestamp - last_track.timestamp
            
            if dt > 0:
                # Velocity
                dx = position[0] - last_track.position[0]
                dy = position[1] - last_track.position[1]
                velocity = (dx/dt, dy/dt)
                
                # Acceleration
                if len(self.pointer_track) > 1:
                    prev_velocity = last_track.velocity
                    dvx = velocity[0] - prev_velocity[0]
                    dvy = velocity[1] - prev_velocity[1]
                    acceleration = np.sqrt(dvx*dvx + dvy*dvy) / dt
        
        # Determine if currently writing
        is_writing = (len(self.gesture_history) > 0 and 
                     self.gesture_history[-1]['gesture_type'] == GestureType.WRITING)
        
        # Add to track
        track_point = PointerTrack(
            timestamp=timestamp,
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            is_writing=is_writing
        )
        
        self.pointer_track.append(track_point)
        
        # Limit history size
        if len(self.pointer_track) > self.max_track_history:
            self.pointer_track.pop(0)
    
    def _update_gesture_history(self, gestures: List[GestureResult], timestamp: float):
        """Update gesture detection history."""
        
        for gesture in gestures:
            history_entry = {
                'timestamp': timestamp,
                'gesture_type': gesture.gesture_type,
                'confidence': gesture.confidence,
                'motion_intensity': gesture.writing_motion or 0.0
            }
            
            self.gesture_history.append(history_entry)
        
        # Limit history size
        if len(self.gesture_history) > self.max_track_history:
            self.gesture_history.pop(0)
    
    def get_writing_activity_score(self, time_window: float = 5.0) -> float:
        """
        Get writing activity score over recent time window.
        
        Args:
            time_window: Time window in seconds to analyze
        
        Returns:
            Writing activity score (0-1)
        """
        if not self.gesture_history:
            return 0.0
        
        current_time = self.gesture_history[-1]['timestamp']
        cutoff_time = current_time - time_window
        
        # Get recent gestures
        recent_gestures = [
            g for g in self.gesture_history 
            if g['timestamp'] >= cutoff_time
        ]
        
        if not recent_gestures:
            return 0.0
        
        # Count writing activity
        writing_frames = sum(
            1 for g in recent_gestures 
            if g['gesture_type'] == GestureType.WRITING and g['confidence'] > 0.5
        )
        
        # Calculate ratio
        writing_ratio = writing_frames / len(recent_gestures)
        
        return writing_ratio
    
    def get_pointing_targets(self, time_window: float = 3.0) -> List[Tuple[float, float]]:
        """
        Get recent pointing targets.
        
        Args:
            time_window: Time window in seconds
        
        Returns:
            List of (x, y) pointing target coordinates
        """
        if not self.gesture_history:
            return []
        
        current_time = self.gesture_history[-1]['timestamp']
        cutoff_time = current_time - time_window
        
        pointing_targets = []
        
        for entry in self.gesture_history:
            if (entry['timestamp'] >= cutoff_time and 
                entry['gesture_type'] == GestureType.POINTING and
                entry['confidence'] > 0.7):
                
                # Find corresponding pointer track
                for track in self.pointer_track:
                    if abs(track.timestamp - entry['timestamp']) < 0.1:  # Match within 100ms
                        pointing_targets.append(track.position)
                        break
        
        return pointing_targets
    
    def analyze_writing_patterns(self, time_window: float = 10.0) -> Dict[str, Any]:
        """
        Analyze writing patterns over time window.
        
        Returns:
            Dictionary with pattern analysis
        """
        if not self.pointer_track:
            return {'stroke_count': 0, 'avg_velocity': 0.0, 'writing_area': 0.0}
        
        current_time = self.pointer_track[-1].timestamp
        cutoff_time = current_time - time_window
        
        # Filter writing tracks
        writing_tracks = [
            track for track in self.pointer_track
            if track.timestamp >= cutoff_time and track.is_writing
        ]
        
        if not writing_tracks:
            return {'stroke_count': 0, 'avg_velocity': 0.0, 'writing_area': 0.0}
        
        # Count strokes (segments of continuous writing)
        stroke_count = 0
        in_stroke = False
        
        for track in writing_tracks:
            if track.is_writing and not in_stroke:
                stroke_count += 1
                in_stroke = True
            elif not track.is_writing:
                in_stroke = False
        
        # Calculate average velocity
        velocities = [np.sqrt(t.velocity[0]**2 + t.velocity[1]**2) for t in writing_tracks]
        avg_velocity = np.mean(velocities) if velocities else 0.0
        
        # Calculate writing area
        if writing_tracks:
            x_coords = [t.position[0] for t in writing_tracks]
            y_coords = [t.position[1] for t in writing_tracks]
            
            width = max(x_coords) - min(x_coords)
            height = max(y_coords) - min(y_coords)
            writing_area = width * height
        else:
            writing_area = 0.0
        
        return {
            'stroke_count': stroke_count,
            'avg_velocity': avg_velocity,
            'writing_area': writing_area,
            'total_writing_time': len(writing_tracks) * 0.033  # Assume 30fps
        }


# Global instance
_gesture_detector: Optional[GestureDetector] = None


def get_gesture_detector() -> GestureDetector:
    """Get or create global gesture detector."""
    global _gesture_detector
    if _gesture_detector is None:
        _gesture_detector = GestureDetector()
    return _gesture_detector


def detect_gestures_in_frame(
    frame: np.ndarray, 
    timestamp: float
) -> List[GestureResult]:
    """
    Convenience function for gesture detection.
    """
    detector = get_gesture_detector()
    
    if not detector.is_initialized:
        detector.initialize()
    
    return detector.detect_gestures(frame, timestamp)




