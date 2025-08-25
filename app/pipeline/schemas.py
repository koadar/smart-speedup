"""
Data schemas and models for the smart speedup pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from enum import Enum


class DeviceType(str, Enum):
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"
    AUTO = "auto"


class MotionType(str, Enum):
    EDGE_CANNY = "edge_canny"
    SSIM_CHANGE = "ssim_change"
    OPTICAL_FLOW = "optical_flow"


@dataclass
class VideoInfo:
    """Video metadata."""
    duration: float
    fps: float
    width: int
    height: int
    has_audio: bool


@dataclass
class DetectionRegion:
    """Region of interest for OCR/motion detection."""
    x: int
    y: int
    width: int
    height: int
    confidence: float = 1.0


@dataclass
class MotionFeatures:
    """Motion analysis results for a frame."""
    timestamp: float
    edge_activity: float
    ssim_change: float
    optical_flow_magnitude: float
    combined_motion: float


@dataclass
class OCRResult:
    """OCR detection result."""
    timestamp: float
    text: str
    area_normalized: float
    confidence: float
    bbox: Optional[List[Tuple[int, int]]] = None


@dataclass
class ASRWord:
    """ASR word with timing."""
    start: float
    end: float
    word: str
    confidence: float = 1.0


@dataclass
class SegmentFeatures:
    """Complete feature set for a writing segment."""
    start: float
    end: float
    
    # OCR features
    ocr_area_mean: float
    ocr_area_max: float
    ocr_text_length: int
    
    # Motion features
    edge_motion_mean: float
    edge_motion_max: float
    ssim_change_mean: float
    motion_variance: float
    
    # Audio/speech features
    silence_fraction: float
    speech_fraction: float
    asr_word_count: int
    
    # Matching features
    asr_ocr_token_set_ratio: float
    asr_ocr_partial_ratio: float
    asr_ngram_repetition: float
    semantic_repetition: float
    
    # Hybrid signal
    hybrid_signal_mean: float
    hybrid_signal_growth: float
    
    # Decision factors
    is_static_slide: bool
    is_intro_outro: bool
    quality_score: float
    borderline_flag: bool


@dataclass
class SpeedSegment:
    """Final segment with speed decision."""
    start: float
    end: float
    speed: float
    reason: str
    features: SegmentFeatures
    
    
@dataclass
class WritingBlock:
    """Detected writing block from vision analysis."""
    start: float
    end: float
    confidence: float
    trigger_growth: float
    stability_duration: float


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""
    
    # Models and devices
    whisper_model: str = "tiny"
    whisper_device: DeviceType = DeviceType.CPU
    whisper_language: Optional[str] = None  # auto-detect if None
    ocr_languages: List[str] = field(default_factory=lambda: ["en"])
    gpu_ocr: bool = False
    
    # Vision parameters
    fps_ocr_base: float = 4.0
    fps_ocr_writing: float = 8.0
    ocr_upscale: float = 1.6
    roi_detection: bool = True
    downscale_width: int = 1280
    
    # Writing detection
    min_write_duration: float = 0.6
    max_write_duration: float = 60.0
    text_growth_start: float = 0.12
    text_growth_stop: float = 0.08  # hysteresis
    edge_weight: float = 0.50
    ssim_weight: float = 0.30
    ema_alpha: float = 0.3
    stability_variance_thresh: float = 0.02
    stability_min_duration: float = 0.6
    
    # Decision thresholds
    repeat_thresh: float = 70.0
    repeat_thresh_margin: float = 5.0
    silence_thresh: float = 0.75
    silence_thresh_high: float = 0.90
    max_speed: float = 3.0
    min_segment_length: float = 0.6
    max_segment_length: float = 60.0
    merge_gap_threshold: float = 0.8
    
    # Content analysis
    static_slide_threshold: float = 0.8  # OCR area without motion
    static_slide_duration: float = 3.0
    intro_outro_duration: float = 10.0
    intro_outro_silence_thresh: float = 0.9
    
    # Audio processing
    vad_aggressiveness: int = 3
    audio_sample_rate: int = 16000
    loudness_normalize: bool = False
    crossfade_duration: float = 0.05
    
    # Performance
    enable_caching: bool = True
    enable_chunking: bool = True
    chunk_duration: float = 90.0
    max_workers: int = 4
    
    # ML Enhancement
    use_ml_classifier: bool = True
    train_synthetic_data: bool = True
    
    # Output
    force_speedup_on_writing: bool = False
    force_speed_entire: float = 0.0
    save_artifacts: bool = True
    verbose: bool = False


@dataclass
class PipelineResult:
    """Complete pipeline execution result."""
    video_info: VideoInfo
    writing_blocks: List[WritingBlock]
    speed_segments: List[SpeedSegment]
    processing_time: float
    artifacts: Dict[str, str]
    cache_hits: int = 0
    cache_misses: int = 0
