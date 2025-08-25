"""Decision components for the smart speedup pipeline."""

from .text_matching import (
    normalize_text_advanced,
    compute_text_similarity,
    compute_repetition_score
)
from .semantic_analysis import (
    compute_semantic_repetition_score,
    compute_temporal_semantic_repetition_score,
    SemanticAnalyzer
)
from .classifier import SpeedDecisionClassifier, create_synthetic_training_data
from .builder import (
    extract_segment_features,
    decide_segment_speed,
    build_speed_segments
)

__all__ = [
    "normalize_text_advanced",
    "compute_text_similarity", 
    "compute_repetition_score",
    "compute_semantic_repetition_score",
    "compute_temporal_semantic_repetition_score",
    "SemanticAnalyzer",
    "SpeedDecisionClassifier",
    "create_synthetic_training_data",
    "extract_segment_features",
    "decide_segment_speed",
    "build_speed_segments",
]
