"""
Tests for decision building and segment features.
"""

import pytest
from app.pipeline.decision.builder import decide_segment_speed, _pick_speed_by_silence, _pick_speed_by_repetition
from app.pipeline.schemas import SegmentFeatures, PipelineConfig


class TestSpeedDecision:
    
    def test_high_silence_speeds_up(self):
        features = SegmentFeatures(
            start=10.0,
            end=20.0,
            ocr_area_mean=0.5,
            ocr_area_max=0.8,
            ocr_text_length=10,
            edge_motion_mean=0.1,
            edge_motion_max=0.2,
            ssim_change_mean=0.1,
            motion_variance=0.05,
            silence_fraction=0.9,  # High silence
            speech_fraction=0.1,
            asr_word_count=2,
            asr_ocr_token_set_ratio=30.0,  # Low repetition
            asr_ocr_partial_ratio=25.0,
            asr_ngram_repetition=0.0,
            semantic_repetition=0.0,
            hybrid_signal_mean=0.3,
            hybrid_signal_growth=0.15,
            is_static_slide=False,
            is_intro_outro=False,
            quality_score=0.8,
            borderline_flag=False
        )
        
        config = PipelineConfig()
        speed, reason = decide_segment_speed(features, config)
        
        assert speed > 1.0
        assert "silence" in reason
    
    def test_high_repetition_speeds_up(self):
        features = SegmentFeatures(
            start=10.0,
            end=20.0,
            ocr_area_mean=0.5,
            ocr_area_max=0.8,
            ocr_text_length=10,
            edge_motion_mean=0.1,
            edge_motion_max=0.2,
            ssim_change_mean=0.1,
            motion_variance=0.05,
            silence_fraction=0.3,  # Low silence
            speech_fraction=0.7,
            asr_word_count=20,
            asr_ocr_token_set_ratio=85.0,  # High repetition
            asr_ocr_partial_ratio=80.0,
            asr_ngram_repetition=0.0,
            semantic_repetition=0.0,
            hybrid_signal_mean=0.3,
            hybrid_signal_growth=0.15,
            is_static_slide=False,
            is_intro_outro=False,
            quality_score=0.8,
            borderline_flag=False
        )
        
        config = PipelineConfig()
        speed, reason = decide_segment_speed(features, config)
        
        assert speed > 1.0
        assert "repetition" in reason
    
    def test_intro_outro_protection(self):
        features = SegmentFeatures(
            start=5.0,  # Early in video
            end=8.0,
            ocr_area_mean=0.5,
            ocr_area_max=0.8,
            ocr_text_length=10,
            edge_motion_mean=0.1,
            edge_motion_max=0.2,
            ssim_change_mean=0.1,
            motion_variance=0.05,
            silence_fraction=0.9,  # High silence
            speech_fraction=0.1,
            asr_word_count=2,
            asr_ocr_token_set_ratio=85.0,  # High repetition
            asr_ocr_partial_ratio=80.0,
            asr_ngram_repetition=0.0,
            semantic_repetition=0.0,
            hybrid_signal_mean=0.3,
            hybrid_signal_growth=0.15,
            is_static_slide=False,
            is_intro_outro=True,  # Marked as intro/outro
            quality_score=0.8,
            borderline_flag=False
        )
        
        config = PipelineConfig()
        speed, reason = decide_segment_speed(features, config)
        
        # Should not speed up intro/outro even with high silence/repetition
        assert speed == 1.0
        assert "intro_outro_protection" in reason
    
    def test_static_slide_with_speech(self):
        features = SegmentFeatures(
            start=30.0,
            end=40.0,
            ocr_area_mean=0.9,  # High OCR area
            ocr_area_max=0.95,
            ocr_text_length=50,
            edge_motion_mean=0.01,  # Low motion
            edge_motion_max=0.02,
            ssim_change_mean=0.01,
            motion_variance=0.001,
            silence_fraction=0.2,  # Low silence (lots of speech)
            speech_fraction=0.8,
            asr_word_count=40,
            asr_ocr_token_set_ratio=20.0,  # Low repetition
            asr_ocr_partial_ratio=15.0,
            asr_ngram_repetition=0.0,
            semantic_repetition=0.0,
            hybrid_signal_mean=0.9,
            hybrid_signal_growth=0.0,
            is_static_slide=True,  # Detected as static slide
            is_intro_outro=False,
            quality_score=0.8,
            borderline_flag=False
        )
        
        config = PipelineConfig()
        speed, reason = decide_segment_speed(features, config)
        
        # Should not speed up static slide with lots of speech
        assert speed == 1.0
        assert "static_slide" in reason
    
    def test_no_criteria_met(self):
        features = SegmentFeatures(
            start=30.0,
            end=40.0,
            ocr_area_mean=0.3,
            ocr_area_max=0.5,
            ocr_text_length=15,
            edge_motion_mean=0.1,
            edge_motion_max=0.2,
            ssim_change_mean=0.1,
            motion_variance=0.05,
            silence_fraction=0.3,  # Low silence
            speech_fraction=0.7,
            asr_word_count=20,
            asr_ocr_token_set_ratio=30.0,  # Low repetition
            asr_ocr_partial_ratio=25.0,
            asr_ngram_repetition=5.0,  # Low n-gram repetition
            semantic_repetition=0.0,
            hybrid_signal_mean=0.3,
            hybrid_signal_growth=0.1,
            is_static_slide=False,
            is_intro_outro=False,
            quality_score=0.8,
            borderline_flag=False
        )
        
        config = PipelineConfig()
        speed, reason = decide_segment_speed(features, config)
        
        # Should not speed up - no criteria met
        assert speed == 1.0
        assert "no_criteria_met" in reason


class TestSpeedPickers:
    
    def test_pick_speed_by_silence(self):
        # Very high silence
        assert _pick_speed_by_silence(0.95, 4.0) == 4.0
        
        # High silence
        assert _pick_speed_by_silence(0.85, 4.0) == 3.0
        
        # Moderate silence
        assert _pick_speed_by_silence(0.75, 4.0) == 2.0
        
        # Low silence
        assert _pick_speed_by_silence(0.65, 4.0) == 1.0
    
    def test_pick_speed_by_repetition(self):
        # Very high repetition
        assert _pick_speed_by_repetition(90.0, 4.0) == 3.0
        
        # High repetition
        assert _pick_speed_by_repetition(80.0, 4.0) == 2.5
        
        # Moderate repetition
        assert _pick_speed_by_repetition(70.0, 4.0) == 2.0
        
        # Low repetition
        assert _pick_speed_by_repetition(60.0, 4.0) == 1.0
    
    def test_max_speed_clamping(self):
        # Should clamp to max_speed
        assert _pick_speed_by_silence(0.95, 2.0) == 2.0
        assert _pick_speed_by_repetition(90.0, 2.0) == 2.0


if __name__ == "__main__":
    pytest.main([__file__])




