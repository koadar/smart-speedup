"""
Tests for text matching and normalization.
"""

import pytest
from app.pipeline.decision.text_matching import (
    normalize_text_advanced,
    compute_text_similarity,
    compute_repetition_score
)


class TestTextNormalization:
    
    def test_basic_normalization(self):
        text = "Hello, World! This is a test."
        normalized = normalize_text_advanced(text)
        assert normalized == "hello world this is a test"
    
    def test_ocr_error_correction(self):
        text = "H3ll0 W0r1d! 1t's @ t3st."
        normalized = normalize_text_advanced(text)
        # Should correct: 3->e, 0->o, 1->l, @->a
        assert "hello" in normalized
        assert "world" in normalized
        assert "lt" in normalized  # "1t" -> "lt"
        assert "a test" in normalized  # "@ t3st" -> "a test"
    
    def test_math_symbol_normalization(self):
        text = "α + β = γ, ∑ from 1 to ∞"
        normalized = normalize_text_advanced(text)
        assert "alpha" in normalized
        assert "beta" in normalized
        assert "gamma" in normalized
        assert "sum" in normalized
        assert "infinity" in normalized
    
    def test_repeated_character_collapsing(self):
        text = "Helllllo woooorrrllldd"
        normalized = normalize_text_advanced(text)
        assert normalized == "hello world"
    
    def test_number_normalization(self):
        text = "one two three four"
        normalized = normalize_text_advanced(text)
        assert "1 2 3 4" in normalized


class TestTextSimilarity:
    
    def test_identical_texts(self):
        text1 = "This is a test"
        text2 = "This is a test"
        result = compute_text_similarity(text1, text2)
        assert result["token_set_ratio"] == 100.0
        assert result["partial_ratio"] == 100.0
        assert result["weighted_score"] == 100.0
    
    def test_reordered_text(self):
        text1 = "quick brown fox"
        text2 = "brown fox quick"
        result = compute_text_similarity(text1, text2)
        # Token set ratio should be high for reordered text
        assert result["token_set_ratio"] > 90.0
    
    def test_ocr_vs_asr_similarity(self):
        ocr_text = "H3ll0 w0r1d"  # OCR with errors
        asr_text = "hello world"   # Clean ASR
        result = compute_text_similarity(ocr_text, asr_text)
        # Should still match well after normalization
        assert result["weighted_score"] > 80.0
    
    def test_different_texts(self):
        text1 = "The quick brown fox"
        text2 = "The slow white rabbit"
        result = compute_text_similarity(text1, text2)
        # Should have low similarity
        assert result["weighted_score"] < 50.0


class TestRepetitionScore:
    
    def test_no_repetition(self):
        text = "The quick brown fox jumps over the lazy dog"
        score = compute_repetition_score(text)
        assert score == 0.0
    
    def test_high_repetition(self):
        text = "hello world hello world hello world hello world"
        score = compute_repetition_score(text, window_size=2)
        assert score > 50.0
    
    def test_partial_repetition(self):
        text = "The quick brown fox the quick brown rabbit"
        score = compute_repetition_score(text, window_size=3)
        assert 0 < score < 100


if __name__ == "__main__":
    pytest.main([__file__])




