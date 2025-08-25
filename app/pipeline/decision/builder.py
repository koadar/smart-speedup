"""
Decision builder: feature fusion, classification, and segment building.
"""

from __future__ import annotations

import math
from typing import List, Optional, Callable, Dict, Any
from dataclasses import replace

from ..schemas import (
    SegmentFeatures, SpeedSegment, WritingBlock, OCRResult, ASRWord,
    MotionFeatures, PipelineConfig
)
from ..asr import extract_transcript_text, compute_ngram_repetition
from ..vision import extract_text_for_timerange, detect_static_slide
from ..vad import compute_silence_fraction, compute_speech_fraction
from .text_matching import compute_text_similarity, compute_repetition_score
from .semantic_analysis import compute_semantic_repetition_score
from .classifier import SpeedDecisionClassifier


def extract_segment_features(
    writing_block: WritingBlock,
    ocr_results: List[OCRResult],
    asr_words: List[ASRWord],
    motion_history: List[MotionFeatures],
    speech_flags: List[bool],
    vad_frame_duration: float,
    config: PipelineConfig,
    video_duration: float
) -> SegmentFeatures:
    """Extract comprehensive features for a writing segment."""
    
    start, end = writing_block.start, writing_block.end
    
    # OCR features
    segment_ocr = [r for r in ocr_results if start - 0.5 <= r.timestamp <= end + 0.5]
    ocr_areas = [r.area_normalized for r in segment_ocr]
    ocr_text = extract_text_for_timerange(ocr_results, start, end)
    
    ocr_area_mean = sum(ocr_areas) / len(ocr_areas) if ocr_areas else 0.0
    ocr_area_max = max(ocr_areas) if ocr_areas else 0.0
    ocr_text_length = len(ocr_text.split())
    
    # Motion features
    segment_motion = [m for m in motion_history if start <= m.timestamp <= end]
    edge_motions = [m.edge_activity for m in segment_motion]
    ssim_changes = [m.ssim_change for m in segment_motion]
    combined_motions = [m.combined_motion for m in segment_motion]
    
    edge_motion_mean = sum(edge_motions) / len(edge_motions) if edge_motions else 0.0
    edge_motion_max = max(edge_motions) if edge_motions else 0.0
    ssim_change_mean = sum(ssim_changes) / len(ssim_changes) if ssim_changes else 0.0
    motion_variance = _compute_variance(combined_motions) if len(combined_motions) > 1 else 0.0
    
    # Audio/speech features
    silence_fraction = compute_silence_fraction(speech_flags, vad_frame_duration, start, end)
    speech_fraction = compute_speech_fraction(speech_flags, vad_frame_duration, start, end)
    
    # ASR features
    asr_text = extract_transcript_text(asr_words, start, end)
    asr_word_count = len(asr_text.split())
    asr_ngram_repetition = compute_ngram_repetition(
        [w for w in asr_words if start <= w.start <= end], n=3
    )
    
    # Text matching features
    similarity = compute_text_similarity(ocr_text, asr_text, use_stemming=False)
    asr_ocr_token_set_ratio = similarity["token_set_ratio"]
    asr_ocr_partial_ratio = similarity["partial_ratio"]
    
    # Semantic repetition using sentence embeddings
    semantic_repetition = compute_semantic_repetition_score(asr_text, ocr_text)
    
    # Hybrid signal features
    hybrid_signal_mean = max(ocr_area_mean, config.edge_weight * edge_motion_mean)
    hybrid_signal_growth = writing_block.trigger_growth
    
    # Content analysis flags
    is_static_slide = detect_static_slide(
        segment_motion,
        ocr_areas,
        config.static_slide_duration,
        config.static_slide_threshold,
        0.02  # motion threshold
    )
    
    is_intro_outro = _is_intro_outro_segment(start, end, video_duration, config)
    
    # Quality and borderline assessment
    quality_score = _compute_quality_score(
        asr_ocr_token_set_ratio, silence_fraction, motion_variance, ocr_area_mean
    )
    
    borderline_flag = _is_borderline_decision(
        asr_ocr_token_set_ratio, silence_fraction, config
    )
    
    return SegmentFeatures(
        start=start,
        end=end,
        ocr_area_mean=ocr_area_mean,
        ocr_area_max=ocr_area_max,
        ocr_text_length=ocr_text_length,
        edge_motion_mean=edge_motion_mean,
        edge_motion_max=edge_motion_max,
        ssim_change_mean=ssim_change_mean,
        motion_variance=motion_variance,
        silence_fraction=silence_fraction,
        speech_fraction=speech_fraction,
        asr_word_count=asr_word_count,
        asr_ocr_token_set_ratio=asr_ocr_token_set_ratio,
        asr_ocr_partial_ratio=asr_ocr_partial_ratio,
        asr_ngram_repetition=asr_ngram_repetition,
        semantic_repetition=semantic_repetition,
        hybrid_signal_mean=hybrid_signal_mean,
        hybrid_signal_growth=hybrid_signal_growth,
        is_static_slide=is_static_slide,
        is_intro_outro=is_intro_outro,
        quality_score=quality_score,
        borderline_flag=borderline_flag
    )


def decide_segment_speed(
    features: SegmentFeatures,
    config: PipelineConfig,
    classifier: Optional[SpeedDecisionClassifier] = None
) -> tuple[float, str]:
    """
    Decide speed for a segment using ML classifier or rule-based fallback.
    
    Returns:
        (speed_multiplier, reason)
    """
    # Handle forced modes
    if config.force_speedup_on_writing:
        return 2.5, "forced_writing"
    
    # Special cases (always rule-based)
    if features.is_intro_outro and features.silence_fraction < config.intro_outro_silence_thresh:
        return 1.0, "intro_outro_protection"
    
    if features.is_static_slide and features.silence_fraction < config.silence_thresh_high:
        return 1.0, "static_slide_with_speech"
    
    # Use ML classifier if available and trained
    if classifier and classifier.is_trained:
        return classifier.predict_speed_multiplier(features, config)
    
    # Fallback to rule-based logic
    return _rule_based_decision(features, config)


def _rule_based_decision(features: SegmentFeatures, config: PipelineConfig) -> tuple[float, str]:
    """Rule-based decision logic (fallback when ML classifier not available)."""
    
    # Main decision logic with quality margin
    repeat_thresh = config.repeat_thresh
    if features.quality_score < 0.7:  # Lower quality requires higher confidence
        repeat_thresh += config.repeat_thresh_margin
    
    # High silence always speeds up
    if features.silence_fraction >= config.silence_thresh_high:
        return _pick_speed_by_silence(features.silence_fraction, config.max_speed), "rule_high_silence"
    
    # High repetition speeds up
    if features.asr_ocr_token_set_ratio >= repeat_thresh:
        return _pick_speed_by_repetition(features.asr_ocr_token_set_ratio, config.max_speed), "rule_high_repetition"
    
    # Semantic repetition (new!)
    if features.semantic_repetition >= 75.0:  # High semantic similarity
        return min(2.5, config.max_speed), "rule_semantic_repetition"
    
    # Moderate silence with some repetition
    if (features.silence_fraction >= config.silence_thresh and 
        features.asr_ocr_token_set_ratio >= repeat_thresh - config.repeat_thresh_margin):
        return min(2.0, config.max_speed), "rule_moderate_silence_repetition"
    
    # N-gram repetition in ASR (verbal repetition)
    if features.asr_ngram_repetition >= 30.0:  # 30% n-gram repetition
        return min(2.0, config.max_speed), "rule_verbal_repetition"
    
    # Combined semantic + moderate text repetition
    if (features.semantic_repetition >= 50.0 and 
        features.asr_ocr_token_set_ratio >= repeat_thresh - 10):
        return min(1.5, config.max_speed), "rule_semantic_text_combo"
    
    # No speed up
    return 1.0, "rule_no_criteria_met"


def build_speed_segments(
    writing_blocks: List[WritingBlock],
    ocr_results: List[OCRResult],
    asr_words: List[ASRWord],
    motion_history: List[MotionFeatures],
    speech_flags: List[bool],
    vad_frame_duration: float,
    config: PipelineConfig,
    video_duration: float,
    progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    classifier: Optional[SpeedDecisionClassifier] = None
) -> List[SpeedSegment]:
    """Build final speed segments with features and decisions."""
    
    if not writing_blocks:
        return []
    
    segments = []
    
    for i, block in enumerate(writing_blocks):
        # Extract features
        features = extract_segment_features(
            block, ocr_results, asr_words, motion_history,
            speech_flags, vad_frame_duration, config, video_duration
        )
        
        # Make speed decision
        speed, reason = decide_segment_speed(features, config, classifier)
        
        # Apply length constraints
        duration = features.end - features.start
        if duration < config.min_segment_length:
            speed = 1.0
            reason = "too_short"
        elif duration > config.max_segment_length:
            # Potentially split long segments, but for now just limit
            speed = min(speed, 2.0)
            reason = f"{reason}_long_segment"
        
        # Create segment
        segment = SpeedSegment(
            start=features.start,
            end=features.end,
            speed=speed,
            reason=reason,
            features=features
        )
        
        segments.append(segment)
        
        if progress_callback:
            progress_callback("decision.segment", {
                "index": i,
                "start": features.start,
                "end": features.end,
                "speed": speed,
                "reason": reason,
                "match_score": features.asr_ocr_token_set_ratio,
                "silence": features.silence_fraction,
                "borderline": features.borderline_flag
            })
    
    # Merge adjacent segments with similar speeds
    merged_segments = _merge_similar_segments(segments, config)
    
    if progress_callback:
        progress_callback("decision.merged", {
            "original_count": len(segments),
            "merged_count": len(merged_segments)
        })
    
    return merged_segments


def _compute_variance(values: List[float]) -> float:
    """Compute variance of a list of values."""
    if len(values) < 2:
        return 0.0
    
    mean = sum(values) / len(values)
    squared_diffs = [(x - mean) ** 2 for x in values]
    return sum(squared_diffs) / len(squared_diffs)


# Note: _compute_semantic_repetition removed - now using sentence embeddings directly


def _is_intro_outro_segment(
    start: float, 
    end: float, 
    video_duration: float, 
    config: PipelineConfig
) -> bool:
    """Check if segment is in intro/outro region."""
    return (
        start < config.intro_outro_duration or
        end > video_duration - config.intro_outro_duration
    )


def _compute_quality_score(
    match_score: float,
    silence_fraction: float,
    motion_variance: float,
    ocr_area: float
) -> float:
    """
    Compute overall quality score for the segment features.
    Higher score = more confident in the features.
    """
    # Factors that increase confidence
    factors = []
    
    # Clear text match or clear silence
    if match_score > 80 or silence_fraction > 0.8:
        factors.append(0.4)
    elif match_score > 60 or silence_fraction > 0.6:
        factors.append(0.2)
    
    # Stable motion (consistent writing activity)
    if motion_variance < 0.05:
        factors.append(0.3)
    elif motion_variance < 0.1:
        factors.append(0.15)
    
    # Adequate OCR area
    if ocr_area > 0.1:
        factors.append(0.3)
    elif ocr_area > 0.05:
        factors.append(0.15)
    
    return min(1.0, sum(factors))


def _is_borderline_decision(
    match_score: float,
    silence_fraction: float,
    config: PipelineConfig
) -> bool:
    """Check if decision is borderline and might need review."""
    margin = 5.0  # 5% margin
    
    return (
        abs(match_score - config.repeat_thresh) <= margin or
        abs(silence_fraction - config.silence_thresh) <= 0.05
    )


def _pick_speed_by_silence(silence_fraction: float, max_speed: float) -> float:
    """Pick speed based on silence fraction."""
    if silence_fraction >= 0.95:
        return min(4.0, max_speed)
    elif silence_fraction >= 0.85:
        return min(3.0, max_speed)
    elif silence_fraction >= 0.75:
        return min(2.0, max_speed)
    else:
        return 1.0


def _pick_speed_by_repetition(match_score: float, max_speed: float) -> float:
    """Pick speed based on repetition match score."""
    if match_score >= 90:
        return min(3.0, max_speed)
    elif match_score >= 80:
        return min(2.5, max_speed)
    elif match_score >= 70:
        return min(2.0, max_speed)
    else:
        return 1.0


def _merge_similar_segments(
    segments: List[SpeedSegment],
    config: PipelineConfig
) -> List[SpeedSegment]:
    """Merge adjacent segments with similar speeds."""
    if not segments:
        return []
    
    # Sort by start time
    segments = sorted(segments, key=lambda s: s.start)
    
    merged = []
    current = segments[0]
    
    for next_segment in segments[1:]:
        # Check if we should merge
        speed_diff = abs(current.speed - next_segment.speed)
        time_gap = next_segment.start - current.end
        
        should_merge = (
            speed_diff <= 0.25 and
            time_gap <= config.merge_gap_threshold and
            current.speed > 1.0  # Only merge sped-up segments
        )
        
        if should_merge:
            # Merge segments
            merged_features = replace(
                current.features,
                end=next_segment.end,
                # Take weighted average of key metrics
                asr_ocr_token_set_ratio=(
                    current.features.asr_ocr_token_set_ratio + 
                    next_segment.features.asr_ocr_token_set_ratio
                ) / 2,
                silence_fraction=(
                    current.features.silence_fraction + 
                    next_segment.features.silence_fraction
                ) / 2
            )
            
            current = SpeedSegment(
                start=current.start,
                end=next_segment.end,
                speed=max(current.speed, next_segment.speed),  # Take higher speed
                reason=f"merged_{current.reason}",
                features=merged_features
            )
        else:
            # No merge, add current and move to next
            merged.append(current)
            current = next_segment
    
    # Add the last segment
    merged.append(current)
    
    return merged
