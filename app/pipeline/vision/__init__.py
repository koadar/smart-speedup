"""Vision components for the smart speedup pipeline."""

from .preprocessing import preprocess_for_ocr, detect_board_roi, downscale_frame
from .motion import MotionDetector, detect_static_slide
from .ocr import extract_text_from_video, extract_text_for_timerange
from .writing_detector import WritingDetector
from .advanced_ocr import AdvancedOCREngine, process_frame_advanced_ocr
from .gesture_detection import GestureDetector, detect_gestures_in_frame

__all__ = [
    "preprocess_for_ocr",
    "detect_board_roi", 
    "downscale_frame",
    "MotionDetector",
    "detect_static_slide",
    "extract_text_from_video",
    "extract_text_for_timerange",
    "WritingDetector",
    "AdvancedOCREngine",
    "process_frame_advanced_ocr",
    "GestureDetector", 
    "detect_gestures_in_frame",
]
