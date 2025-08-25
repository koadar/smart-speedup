"""VAD components for the smart speedup pipeline."""

from .webrtc import analyze_speech_activity, compute_silence_fraction, compute_speech_fraction

__all__ = ["analyze_speech_activity", "compute_silence_fraction", "compute_speech_fraction"]

