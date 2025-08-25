"""
ML-based decision classifier using logistic regression.
"""

from __future__ import annotations

import os
import pickle
import numpy as np
from typing import List, Optional, Tuple
from dataclasses import asdict

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, accuracy_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    # Dummy classes for when sklearn is not available
    class LogisticRegression:
        def __init__(self, *args, **kwargs):
            pass
        def fit(self, X, y):
            pass
        def predict(self, X):
            return [False] * len(X)
        def predict_proba(self, X):
            return [[0.5, 0.5]] * len(X)
    
    class StandardScaler:
        def __init__(self):
            pass
        def fit(self, X):
            pass
        def transform(self, X):
            return X
    
    def train_test_split(*args, **kwargs):
        return args[0], args[0], args[1], args[1]
    
    def classification_report(*args, **kwargs):
        return {}
    
    def accuracy_score(*args, **kwargs):
        return 0.5

from ..schemas import SegmentFeatures, PipelineConfig


class SpeedDecisionClassifier:
    """
    Logistic regression classifier for speed-up decisions.
    
    Features used:
    - OCR area (mean, max)
    - Edge motion (mean, max) 
    - SSIM change mean
    - Motion variance
    - Silence fraction
    - Speech fraction
    - ASR word count (normalized)
    - ASR↔OCR token set ratio
    - ASR↔OCR partial ratio
    - ASR n-gram repetition
    - Semantic repetition
    - Hybrid signal (mean, growth)
    - Quality score
    - Is static slide (binary)
    - Is intro/outro (binary)
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.model = LogisticRegression(
            random_state=42,
            class_weight='balanced',  # Handle imbalanced data
            max_iter=1000
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = [
            'ocr_area_mean', 'ocr_area_max', 'ocr_text_length_norm',
            'edge_motion_mean', 'edge_motion_max', 'ssim_change_mean', 'motion_variance',
            'silence_fraction', 'speech_fraction', 'asr_word_count_norm',
            'asr_ocr_token_set_ratio', 'asr_ocr_partial_ratio', 
            'asr_ngram_repetition', 'semantic_repetition',
            'hybrid_signal_mean', 'hybrid_signal_growth',
            'quality_score', 'is_static_slide', 'is_intro_outro'
        ]
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def extract_features(self, segment_features: SegmentFeatures) -> np.ndarray:
        """Extract feature vector from SegmentFeatures."""
        
        # Normalize text length and word count by duration
        duration = max(0.1, segment_features.end - segment_features.start)
        ocr_text_length_norm = segment_features.ocr_text_length / duration
        asr_word_count_norm = segment_features.asr_word_count / duration
        
        feature_vector = np.array([
            segment_features.ocr_area_mean,
            segment_features.ocr_area_max,
            ocr_text_length_norm,
            segment_features.edge_motion_mean,
            segment_features.edge_motion_max,
            segment_features.ssim_change_mean,
            segment_features.motion_variance,
            segment_features.silence_fraction,
            segment_features.speech_fraction,
            asr_word_count_norm,
            segment_features.asr_ocr_token_set_ratio / 100.0,  # Normalize to 0-1
            segment_features.asr_ocr_partial_ratio / 100.0,
            segment_features.asr_ngram_repetition / 100.0,
            segment_features.semantic_repetition / 100.0,
            segment_features.hybrid_signal_mean,
            segment_features.hybrid_signal_growth,
            segment_features.quality_score,
            float(segment_features.is_static_slide),
            float(segment_features.is_intro_outro)
        ])
        
        return feature_vector
    
    def predict_speed_up(
        self, 
        segment_features: SegmentFeatures, 
        config: PipelineConfig
    ) -> Tuple[bool, float, str]:
        """
        Predict whether to speed up a segment.
        
        Returns:
            (should_speed_up, confidence, reason)
        """
        if not self.is_trained:
            # Fallback to rule-based logic if not trained
            return self._rule_based_fallback(segment_features, config)
        
        # Extract and scale features
        features = self.extract_features(segment_features).reshape(1, -1)
        features_scaled = self.scaler.transform(features)
        
        # Get prediction and probability
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        confidence = max(probabilities)
        
        # Generate reason based on feature importance
        reason = self._generate_reason(segment_features, features_scaled[0])
        
        return bool(prediction), confidence, reason
    
    def predict_speed_multiplier(
        self, 
        segment_features: SegmentFeatures, 
        config: PipelineConfig
    ) -> Tuple[float, str]:
        """
        Predict speed multiplier based on classification and feature analysis.
        """
        should_speed, confidence, reason = self.predict_speed_up(segment_features, config)
        
        if not should_speed:
            return 1.0, reason
        
        # Determine speed based on feature analysis
        if segment_features.silence_fraction >= 0.9:
            speed = min(4.0, config.max_speed)
            reason = f"ml_high_silence ({reason})"
        elif segment_features.asr_ocr_token_set_ratio >= 85:
            speed = min(3.0, config.max_speed)
            reason = f"ml_high_repetition ({reason})"
        elif segment_features.silence_fraction >= 0.75:
            speed = min(2.5, config.max_speed)
            reason = f"ml_moderate_silence ({reason})"
        elif segment_features.asr_ngram_repetition >= 30:
            speed = min(2.0, config.max_speed)
            reason = f"ml_verbal_repetition ({reason})"
        else:
            speed = min(2.0, config.max_speed)
            reason = f"ml_predicted ({reason})"
        
        # Apply confidence-based adjustment
        if confidence < 0.7:
            speed = min(speed, 2.0)  # Conservative for low confidence
            reason = f"low_confidence_{reason}"
        
        return speed, reason
    
    def train_from_features(
        self, 
        features_list: List[SegmentFeatures], 
        labels: List[bool],
        test_size: float = 0.2
    ) -> dict:
        """
        Train the classifier from feature data.
        
        Args:
            features_list: List of SegmentFeatures
            labels: List of bool (True = should speed up)
        
        Returns:
            Training metrics
        """
        if not SKLEARN_AVAILABLE:
            return {
                'accuracy': 0.5,
                'classification_report': {},
                'feature_importance': {},
                'train_samples': len(features_list),
                'test_samples': 0,
                'error': 'sklearn not available'
            }
        
        if len(features_list) < 10:
            raise ValueError("Need at least 10 samples to train classifier")
        
        # Extract feature matrix
        X = np.array([self.extract_features(f) for f in features_list])
        y = np.array(labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale features
        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = SKLEARN_AVAILABLE
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'feature_importance': dict(zip(self.feature_names, self.model.coef_[0])) if hasattr(self.model, 'coef_') else {},
            'train_samples': len(X_train),
            'test_samples': len(X_test)
        }
        
        return metrics
    
    def save_model(self, model_path: str):
        """Save trained model and scaler."""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'is_trained': self.is_trained,
            'feature_names': self.feature_names
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, model_path: str):
        """Load trained model and scaler."""
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.is_trained = model_data['is_trained']
        self.feature_names = model_data['feature_names']
    
    def _rule_based_fallback(
        self, 
        features: SegmentFeatures, 
        config: PipelineConfig
    ) -> Tuple[bool, float, str]:
        """Fallback to rule-based logic when ML model is not available."""
        
        # Handle forced modes
        if config.force_speedup_on_writing:
            return True, 1.0, "forced_writing"
        
        # Special cases
        if features.is_intro_outro and features.silence_fraction < config.intro_outro_silence_thresh:
            return False, 1.0, "intro_outro_protection"
        
        if features.is_static_slide and features.silence_fraction < config.silence_thresh_high:
            return False, 1.0, "static_slide_with_speech"
        
        # Main decision logic
        repeat_thresh = config.repeat_thresh
        if features.quality_score < 0.7:
            repeat_thresh += config.repeat_thresh_margin
        
        # High silence
        if features.silence_fraction >= config.silence_thresh_high:
            return True, 0.9, "rule_high_silence"
        
        # High repetition
        if features.asr_ocr_token_set_ratio >= repeat_thresh:
            return True, 0.8, "rule_high_repetition"
        
        # Moderate criteria
        if (features.silence_fraction >= config.silence_thresh and 
            features.asr_ocr_token_set_ratio >= repeat_thresh - config.repeat_thresh_margin):
            return True, 0.7, "rule_moderate_silence_repetition"
        
        # N-gram repetition
        if features.asr_ngram_repetition >= 30.0:
            return True, 0.6, "rule_verbal_repetition"
        
        return False, 0.5, "rule_no_criteria_met"
    
    def _generate_reason(self, features: SegmentFeatures, features_scaled: np.ndarray) -> str:
        """Generate human-readable reason based on feature importance."""
        
        # Get feature importance (coefficients)
        if not hasattr(self.model, 'coef_'):
            return "ml_prediction"
        
        coefficients = self.model.coef_[0]
        
        # Find top contributing features
        feature_contributions = coefficients * features_scaled
        top_indices = np.argsort(np.abs(feature_contributions))[-3:][::-1]
        
        reasons = []
        for idx in top_indices:
            feature_name = self.feature_names[idx]
            contribution = feature_contributions[idx]
            
            if abs(contribution) > 0.1:  # Only significant contributions
                if 'silence' in feature_name and contribution > 0:
                    reasons.append("silence")
                elif 'token_set_ratio' in feature_name and contribution > 0:
                    reasons.append("repetition")
                elif 'ngram' in feature_name and contribution > 0:
                    reasons.append("verbal_repeat")
                elif 'motion' in feature_name and contribution > 0:
                    reasons.append("motion")
                elif 'ocr' in feature_name and contribution > 0:
                    reasons.append("text_activity")
        
        if not reasons:
            return "ml_combined_factors"
        
        return "_".join(reasons[:2])  # Top 2 reasons


def create_synthetic_training_data() -> Tuple[List[SegmentFeatures], List[bool]]:
    """
    Create synthetic training data for initial model training.
    This would be replaced with real labeled data in production.
    """
    from ..schemas import SegmentFeatures
    
    features_list = []
    labels = []
    
    # High silence segments (should speed up)
    for i in range(20):
        features = SegmentFeatures(
            start=float(i * 10), end=float(i * 10 + 5),
            ocr_area_mean=np.random.uniform(0.1, 0.8),
            ocr_area_max=np.random.uniform(0.2, 0.9),
            ocr_text_length=np.random.randint(5, 30),
            edge_motion_mean=np.random.uniform(0.01, 0.1),
            edge_motion_max=np.random.uniform(0.02, 0.15),
            ssim_change_mean=np.random.uniform(0.01, 0.1),
            motion_variance=np.random.uniform(0.001, 0.05),
            silence_fraction=np.random.uniform(0.8, 1.0),  # High silence
            speech_fraction=np.random.uniform(0.0, 0.2),
            asr_word_count=np.random.randint(0, 10),
            asr_ocr_token_set_ratio=np.random.uniform(20, 80),
            asr_ocr_partial_ratio=np.random.uniform(15, 75),
            asr_ngram_repetition=np.random.uniform(0, 40),
            semantic_repetition=np.random.uniform(0, 30),
            hybrid_signal_mean=np.random.uniform(0.1, 0.6),
            hybrid_signal_growth=np.random.uniform(0.05, 0.3),
            is_static_slide=np.random.choice([True, False]),
            is_intro_outro=False,
            quality_score=np.random.uniform(0.6, 1.0),
            borderline_flag=np.random.choice([True, False])
        )
        features_list.append(features)
        labels.append(True)  # Should speed up
    
    # High repetition segments (should speed up)
    for i in range(20):
        features = SegmentFeatures(
            start=float(i * 10), end=float(i * 10 + 5),
            ocr_area_mean=np.random.uniform(0.3, 0.9),
            ocr_area_max=np.random.uniform(0.4, 1.0),
            ocr_text_length=np.random.randint(20, 60),
            edge_motion_mean=np.random.uniform(0.05, 0.2),
            edge_motion_max=np.random.uniform(0.1, 0.3),
            ssim_change_mean=np.random.uniform(0.05, 0.2),
            motion_variance=np.random.uniform(0.02, 0.1),
            silence_fraction=np.random.uniform(0.2, 0.6),
            speech_fraction=np.random.uniform(0.4, 0.8),
            asr_word_count=np.random.randint(20, 80),
            asr_ocr_token_set_ratio=np.random.uniform(75, 95),  # High repetition
            asr_ocr_partial_ratio=np.random.uniform(70, 90),
            asr_ngram_repetition=np.random.uniform(20, 60),
            semantic_repetition=np.random.uniform(15, 50),
            hybrid_signal_mean=np.random.uniform(0.3, 0.8),
            hybrid_signal_growth=np.random.uniform(0.1, 0.4),
            is_static_slide=np.random.choice([True, False]),
            is_intro_outro=False,
            quality_score=np.random.uniform(0.7, 1.0),
            borderline_flag=np.random.choice([True, False])
        )
        features_list.append(features)
        labels.append(True)  # Should speed up
    
    # Normal segments (should not speed up)
    for i in range(30):
        features = SegmentFeatures(
            start=float(i * 10), end=float(i * 10 + 5),
            ocr_area_mean=np.random.uniform(0.1, 0.6),
            ocr_area_max=np.random.uniform(0.2, 0.7),
            ocr_text_length=np.random.randint(10, 40),
            edge_motion_mean=np.random.uniform(0.05, 0.15),
            edge_motion_max=np.random.uniform(0.1, 0.25),
            ssim_change_mean=np.random.uniform(0.05, 0.15),
            motion_variance=np.random.uniform(0.02, 0.08),
            silence_fraction=np.random.uniform(0.2, 0.7),  # Moderate silence
            speech_fraction=np.random.uniform(0.3, 0.8),
            asr_word_count=np.random.randint(15, 60),
            asr_ocr_token_set_ratio=np.random.uniform(30, 70),  # Moderate repetition
            asr_ocr_partial_ratio=np.random.uniform(25, 65),
            asr_ngram_repetition=np.random.uniform(0, 25),
            semantic_repetition=np.random.uniform(0, 20),
            hybrid_signal_mean=np.random.uniform(0.2, 0.6),
            hybrid_signal_growth=np.random.uniform(0.05, 0.25),
            is_static_slide=np.random.choice([True, False]),
            is_intro_outro=np.random.choice([True, False]),
            quality_score=np.random.uniform(0.5, 0.9),
            borderline_flag=np.random.choice([True, False])
        )
        features_list.append(features)
        labels.append(False)  # Should not speed up
    
    return features_list, labels
