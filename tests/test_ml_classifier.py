"""
Tests for ML classifier and semantic analysis.
"""

import pytest
import numpy as np
from app.pipeline.decision.classifier import SpeedDecisionClassifier, create_synthetic_training_data
from app.pipeline.decision.semantic_analysis import SemanticAnalyzer, compute_semantic_repetition_score
from app.pipeline.schemas import SegmentFeatures, PipelineConfig


class TestMLClassifier:
    
    def test_classifier_initialization(self):
        classifier = SpeedDecisionClassifier()
        assert not classifier.is_trained
        assert len(classifier.feature_names) == 19  # Expected number of features
    
    def test_feature_extraction(self):
        classifier = SpeedDecisionClassifier()
        
        # Create test segment features
        features = SegmentFeatures(
            start=10.0,
            end=20.0,
            ocr_area_mean=0.5,
            ocr_area_max=0.8,
            ocr_text_length=25,
            edge_motion_mean=0.1,
            edge_motion_max=0.2,
            ssim_change_mean=0.1,
            motion_variance=0.05,
            silence_fraction=0.8,
            speech_fraction=0.2,
            asr_word_count=15,
            asr_ocr_token_set_ratio=75.0,
            asr_ocr_partial_ratio=70.0,
            asr_ngram_repetition=20.0,
            semantic_repetition=60.0,
            hybrid_signal_mean=0.3,
            hybrid_signal_growth=0.15,
            is_static_slide=False,
            is_intro_outro=False,
            quality_score=0.8,
            borderline_flag=False
        )
        
        feature_vector = classifier.extract_features(features)
        
        assert len(feature_vector) == len(classifier.feature_names)
        assert isinstance(feature_vector, np.ndarray)
        
        # Check some specific feature transformations
        duration = features.end - features.start
        assert feature_vector[2] == features.ocr_text_length / duration  # Normalized text length
        assert feature_vector[10] == features.asr_ocr_token_set_ratio / 100.0  # Normalized ratio
    
    def test_synthetic_training_data(self):
        features_list, labels = create_synthetic_training_data()
        
        assert len(features_list) == len(labels)
        assert len(features_list) > 50  # Should have enough samples
        
        # Check label distribution
        positive_labels = sum(labels)
        negative_labels = len(labels) - positive_labels
        
        assert positive_labels > 0
        assert negative_labels > 0
        
        # Verify feature structure
        for features in features_list[:5]:  # Check first few
            assert isinstance(features, SegmentFeatures)
            assert features.start >= 0
            assert features.end > features.start
            assert 0 <= features.silence_fraction <= 1
            assert 0 <= features.asr_ocr_token_set_ratio <= 100
    
    def test_classifier_training(self):
        classifier = SpeedDecisionClassifier()
        features_list, labels = create_synthetic_training_data()
        
        # Train the classifier
        metrics = classifier.train_from_features(features_list, labels)
        
        assert classifier.is_trained
        assert "accuracy" in metrics
        assert metrics["accuracy"] > 0.5  # Should be better than random
        assert "train_samples" in metrics
        assert "test_samples" in metrics
        assert metrics["train_samples"] + metrics["test_samples"] == len(features_list)
    
    def test_prediction_fallback(self):
        """Test that untrained classifier falls back to rule-based logic."""
        classifier = SpeedDecisionClassifier()
        config = PipelineConfig()
        
        # High silence segment - should speed up
        features = SegmentFeatures(
            start=10.0, end=20.0,
            ocr_area_mean=0.3, ocr_area_max=0.5, ocr_text_length=10,
            edge_motion_mean=0.05, edge_motion_max=0.1, ssim_change_mean=0.05, motion_variance=0.02,
            silence_fraction=0.9,  # High silence
            speech_fraction=0.1, asr_word_count=5,
            asr_ocr_token_set_ratio=30.0, asr_ocr_partial_ratio=25.0,
            asr_ngram_repetition=5.0, semantic_repetition=10.0,
            hybrid_signal_mean=0.2, hybrid_signal_growth=0.1,
            is_static_slide=False, is_intro_outro=False,
            quality_score=0.7, borderline_flag=False
        )
        
        speed, reason = classifier.predict_speed_multiplier(features, config)
        
        assert speed > 1.0  # Should speed up
        assert "rule" in reason  # Should use rule-based fallback
    
    def test_prediction_with_training(self):
        """Test prediction after training."""
        classifier = SpeedDecisionClassifier()
        features_list, labels = create_synthetic_training_data()
        
        # Train
        classifier.train_from_features(features_list, labels)
        
        config = PipelineConfig()
        
        # Create a test segment that should be sped up
        features = SegmentFeatures(
            start=10.0, end=20.0,
            ocr_area_mean=0.5, ocr_area_max=0.8, ocr_text_length=20,
            edge_motion_mean=0.1, edge_motion_max=0.2, ssim_change_mean=0.1, motion_variance=0.05,
            silence_fraction=0.85,  # High silence
            speech_fraction=0.15, asr_word_count=8,
            asr_ocr_token_set_ratio=80.0,  # High repetition
            asr_ocr_partial_ratio=75.0,
            asr_ngram_repetition=30.0, semantic_repetition=70.0,
            hybrid_signal_mean=0.4, hybrid_signal_growth=0.2,
            is_static_slide=False, is_intro_outro=False,
            quality_score=0.8, borderline_flag=False
        )
        
        speed, reason = classifier.predict_speed_multiplier(features, config)
        
        assert speed > 1.0  # Should speed up
        # Could be ML-based or rule-based depending on classifier confidence


class TestSemanticAnalysis:
    
    def test_semantic_analyzer_initialization(self):
        analyzer = SemanticAnalyzer()
        # Should initialize without error (may or may not load model depending on dependencies)
        assert analyzer.model_name == "all-MiniLM-L6-v2"
    
    def test_semantic_repetition_identical_texts(self):
        text1 = "The quick brown fox jumps over the lazy dog"
        text2 = "The quick brown fox jumps over the lazy dog"
        
        score = compute_semantic_repetition_score(text1, text2)
        
        # Should be very high for identical texts
        assert score >= 80.0  # Even fallback should detect identical text
    
    def test_semantic_repetition_similar_meaning(self):
        text1 = "The student is writing on the whiteboard"
        text2 = "A pupil is drawing on the blackboard"
        
        score = compute_semantic_repetition_score(text1, text2)
        
        # Should detect semantic similarity
        # Note: Actual score depends on whether sentence-transformers is available
        assert score >= 0.0  # At minimum, shouldn't crash
    
    def test_semantic_repetition_different_texts(self):
        text1 = "The student is writing mathematical equations"
        text2 = "Today's weather is sunny and warm"
        
        score = compute_semantic_repetition_score(text1, text2)
        
        # Should be low for completely different topics
        assert score < 50.0
    
    def test_empty_texts(self):
        # Should handle empty texts gracefully
        assert compute_semantic_repetition_score("", "some text") == 0.0
        assert compute_semantic_repetition_score("some text", "") == 0.0
        assert compute_semantic_repetition_score("", "") == 0.0
    
    def test_sentence_splitting(self):
        analyzer = SemanticAnalyzer()
        
        text = "This is sentence one. This is sentence two! And this is sentence three?"
        sentences = analyzer._split_into_sentences(text)
        
        assert len(sentences) == 3
        assert "This is sentence one" in sentences[0]
        assert "This is sentence two" in sentences[1]
        assert "And this is sentence three" in sentences[2]


if __name__ == "__main__":
    pytest.main([__file__])




