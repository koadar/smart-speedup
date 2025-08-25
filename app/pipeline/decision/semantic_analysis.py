"""
Semantic analysis using sentence embeddings for repetition detection.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


class SemanticAnalyzer:
    """
    Semantic repetition analyzer using sentence embeddings.
    
    Uses all-MiniLM-L6-v2 model for fast, accurate sentence embeddings
    to detect semantic repetition even when exact words differ.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.is_loaded = False
        
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self._load_model()
    
    def _load_model(self):
        """Lazy load the sentence transformer model."""
        try:
            self.model = SentenceTransformer(self.model_name)
            self.is_loaded = True
        except Exception as e:
            print(f"Warning: Could not load sentence transformer model {self.model_name}: {e}")
            self.is_loaded = False
    
    def compute_semantic_repetition(
        self, 
        asr_text: str, 
        ocr_text: str,
        window_size: int = 50,  # words per window
        threshold: float = 0.8   # similarity threshold
    ) -> float:
        """
        Compute semantic repetition score between ASR and OCR text.
        
        Args:
            asr_text: Transcribed speech text
            ocr_text: OCR detected text
            window_size: Number of words per analysis window
            threshold: Cosine similarity threshold for considering repetition
        
        Returns:
            Repetition score (0-100)
        """
        if not self.is_loaded or not SENTENCE_TRANSFORMERS_AVAILABLE:
            return self._fallback_semantic_analysis(asr_text, ocr_text)
        
        if not asr_text or not ocr_text:
            return 0.0
        
        # Split into sentences and normalize
        asr_sentences = self._split_into_sentences(asr_text)
        ocr_sentences = self._split_into_sentences(ocr_text)
        
        if not asr_sentences or not ocr_sentences:
            return 0.0
        
        # Generate embeddings
        try:
            asr_embeddings = self.model.encode(asr_sentences)
            ocr_embeddings = self.model.encode(ocr_sentences)
        except Exception:
            return self._fallback_semantic_analysis(asr_text, ocr_text)
        
        # Compute pairwise similarities
        similarities = []
        
        for asr_emb in asr_embeddings:
            for ocr_emb in ocr_embeddings:
                # Cosine similarity
                similarity = np.dot(asr_emb, ocr_emb) / (
                    np.linalg.norm(asr_emb) * np.linalg.norm(ocr_emb)
                )
                similarities.append(similarity)
        
        if not similarities:
            return 0.0
        
        # Calculate repetition score
        high_similarity_count = sum(1 for sim in similarities if sim >= threshold)
        repetition_score = (high_similarity_count / len(similarities)) * 100
        
        return min(100.0, repetition_score)
    
    def compute_temporal_semantic_repetition(
        self,
        text: str,
        window_size: int = 20,  # words per window
        overlap: int = 10,      # word overlap between windows
        threshold: float = 0.75  # similarity threshold
    ) -> float:
        """
        Compute semantic repetition within a single text using sliding windows.
        
        This detects when a speaker is repeating the same concepts using
        different words (e.g., "the total sum" vs "the overall amount").
        
        Returns:
            Repetition score (0-100)
        """
        if not self.is_loaded or not SENTENCE_TRANSFORMERS_AVAILABLE:
            return self._fallback_temporal_analysis(text)
        
        if not text:
            return 0.0
        
        # Create sliding windows
        words = text.split()
        if len(words) < window_size * 2:
            return 0.0
        
        windows = []
        for i in range(0, len(words) - window_size + 1, window_size - overlap):
            window_text = " ".join(words[i:i + window_size])
            windows.append(window_text)
        
        if len(windows) < 2:
            return 0.0
        
        # Generate embeddings for windows
        try:
            embeddings = self.model.encode(windows)
        except Exception:
            return self._fallback_temporal_analysis(text)
        
        # Compute similarities between adjacent windows
        similarities = []
        for i in range(len(embeddings) - 1):
            similarity = np.dot(embeddings[i], embeddings[i + 1]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1])
            )
            similarities.append(similarity)
        
        # Calculate repetition score
        high_similarity_count = sum(1 for sim in similarities if sim >= threshold)
        repetition_score = (high_similarity_count / len(similarities)) * 100
        
        return min(100.0, repetition_score)
    
    def analyze_content_similarity(
        self,
        asr_text: str,
        ocr_text: str
    ) -> dict:
        """
        Comprehensive semantic analysis between ASR and OCR content.
        
        Returns:
            Dictionary with various similarity metrics
        """
        if not self.is_loaded or not SENTENCE_TRANSFORMERS_AVAILABLE:
            return {
                "semantic_similarity": 0.0,
                "sentence_alignments": [],
                "topic_overlap": 0.0,
                "error": "Sentence transformers not available"
            }
        
        if not asr_text or not ocr_text:
            return {
                "semantic_similarity": 0.0,
                "sentence_alignments": [],
                "topic_overlap": 0.0
            }
        
        try:
            # Overall document similarity
            asr_embedding = self.model.encode([asr_text])[0]
            ocr_embedding = self.model.encode([ocr_text])[0]
            
            overall_similarity = np.dot(asr_embedding, ocr_embedding) / (
                np.linalg.norm(asr_embedding) * np.linalg.norm(ocr_embedding)
            )
            
            # Sentence-level alignments
            asr_sentences = self._split_into_sentences(asr_text)
            ocr_sentences = self._split_into_sentences(ocr_text)
            
            alignments = []
            if asr_sentences and ocr_sentences:
                asr_embs = self.model.encode(asr_sentences)
                ocr_embs = self.model.encode(ocr_sentences)
                
                for i, asr_emb in enumerate(asr_embs):
                    best_match_idx = -1
                    best_similarity = -1
                    
                    for j, ocr_emb in enumerate(ocr_embs):
                        similarity = np.dot(asr_emb, ocr_emb) / (
                            np.linalg.norm(asr_emb) * np.linalg.norm(ocr_emb)
                        )
                        
                        if similarity > best_similarity:
                            best_similarity = similarity
                            best_match_idx = j
                    
                    if best_similarity > 0.5:  # Only meaningful alignments
                        alignments.append({
                            "asr_sentence": asr_sentences[i],
                            "ocr_sentence": ocr_sentences[best_match_idx] if best_match_idx >= 0 else "",
                            "similarity": best_similarity
                        })
            
            # Topic overlap (simplified)
            topic_overlap = min(100.0, overall_similarity * 100)
            
            return {
                "semantic_similarity": overall_similarity * 100,
                "sentence_alignments": alignments,
                "topic_overlap": topic_overlap
            }
            
        except Exception as e:
            return {
                "semantic_similarity": 0.0,
                "sentence_alignments": [],
                "topic_overlap": 0.0,
                "error": str(e)
            }
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using simple rules."""
        # Clean text
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Split on sentence boundaries
        sentences = re.split(r'[.!?]+', text)
        
        # Clean and filter sentences
        sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 3]
        
        return sentences
    
    def _fallback_semantic_analysis(self, asr_text: str, ocr_text: str) -> float:
        """
        Fallback semantic analysis without sentence transformers.
        Uses simple word overlap and common phrases.
        """
        if not asr_text or not ocr_text:
            return 0.0
        
        # Normalize texts
        asr_words = set(re.findall(r'\b\w+\b', asr_text.lower()))
        ocr_words = set(re.findall(r'\b\w+\b', ocr_text.lower()))
        
        if not asr_words or not ocr_words:
            return 0.0
        
        # Jaccard similarity
        intersection = len(asr_words & ocr_words)
        union = len(asr_words | ocr_words)
        
        jaccard_similarity = intersection / union if union > 0 else 0.0
        
        # Convert to percentage
        return jaccard_similarity * 100
    
    def _fallback_temporal_analysis(self, text: str) -> float:
        """
        Fallback temporal analysis using n-gram overlap.
        """
        from .text_matching import compute_repetition_score
        return compute_repetition_score(text, window_size=4)


# Global instance
_semantic_analyzer: Optional[SemanticAnalyzer] = None


def get_semantic_analyzer() -> SemanticAnalyzer:
    """Get or create global semantic analyzer instance."""
    global _semantic_analyzer
    if _semantic_analyzer is None:
        _semantic_analyzer = SemanticAnalyzer()
    return _semantic_analyzer


def compute_semantic_repetition_score(asr_text: str, ocr_text: str) -> float:
    """
    Convenience function for semantic repetition analysis.
    
    This is the main function used by the decision builder.
    """
    analyzer = get_semantic_analyzer()
    return analyzer.compute_semantic_repetition(asr_text, ocr_text)


def compute_temporal_semantic_repetition_score(text: str) -> float:
    """
    Convenience function for temporal semantic repetition within text.
    """
    analyzer = get_semantic_analyzer()
    return analyzer.compute_temporal_semantic_repetition(text)
