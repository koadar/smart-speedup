"""
ASR using faster-whisper with caching and language detection.
"""

from __future__ import annotations

import os
import json
from typing import List, Optional, Callable, Dict, Any

from ..schemas import ASRWord, DeviceType, PipelineConfig
from ..io import TempManager, get_file_hash, extract_audio_pcm, probe_video


def transcribe_audio(
    video_path: str,
    config: PipelineConfig,
    temp_manager: TempManager,
    progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None
) -> tuple[List[ASRWord], Optional[str]]:
    """
    Transcribe audio using faster-whisper with caching.
    
    Returns:
        (words, detected_language)
    """
    from faster_whisper import WhisperModel
    
    # Check cache first
    video_hash = get_file_hash(video_path)
    cache_key = f"asr_{video_hash}_{config.whisper_model}_{config.whisper_language or 'auto'}"
    
    if temp_manager.cache_exists(cache_key, ".json"):
        if progress_callback:
            progress_callback("asr.cache_hit", {"cache_key": cache_key})
        
        cache_path = temp_manager.get_cache_path(cache_key, ".json")
        with open(cache_path, 'r') as f:
            cached_data = json.load(f)
        
        words = [
            ASRWord(
                start=w["start"],
                end=w["end"],
                word=w["word"],
                confidence=w.get("confidence", 1.0)
            )
            for w in cached_data["words"]
        ]
        return words, cached_data.get("language")
    
    # Check if video has audio
    video_info = probe_video(video_path)
    if not video_info.has_audio:
        if progress_callback:
            progress_callback("asr.no_audio", {"message": "Video has no audio track"})
        return [], None
    
    # Extract audio
    audio_path = temp_manager.get_temp_path("audio_16k_mono.wav")
    extract_audio_pcm(video_path, audio_path, config.audio_sample_rate)
    
    if progress_callback:
        progress_callback("asr.init", {
            "model": config.whisper_model,
            "device": config.whisper_device,
            "language": config.whisper_language
        })
    
    # Initialize model
    device = config.whisper_device.value if config.whisper_device != DeviceType.AUTO else "cpu"
    compute_type = "int8" if device != "cuda" else "int8_float16"
    
    model = WhisperModel(
        config.whisper_model,
        device=device,
        compute_type=compute_type
    )
    
    # Transcribe
    segments, info = model.transcribe(
        audio_path,
        language=config.whisper_language,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
        word_timestamps=True
    )
    
    # Extract words
    words = []
    for segment in segments:
        if hasattr(segment, 'words') and segment.words:
            for word in segment.words:
                if word.word and word.word.strip():
                    words.append(ASRWord(
                        start=float(word.start),
                        end=float(word.end),
                        word=word.word.strip(),
                        confidence=getattr(word, 'probability', 1.0)
                    ))
    
    detected_language = getattr(info, 'language', None)
    
    if progress_callback:
        progress_callback("asr.done", {
            "words": len(words),
            "language": detected_language
        })
    
    # Cache results
    cache_data = {
        "words": [
            {
                "start": w.start,
                "end": w.end,
                "word": w.word,
                "confidence": w.confidence
            }
            for w in words
        ],
        "language": detected_language
    }
    
    cache_path = temp_manager.get_temp_path(f"asr_cache_{cache_key}.json")
    with open(cache_path, 'w') as f:
        json.dump(cache_data, f, indent=2)
    
    temp_manager.copy_to_cache(cache_path, cache_key, ".json")
    
    return words, detected_language


def extract_transcript_text(words: List[ASRWord], start_time: float, end_time: float) -> str:
    """Extract transcript text for a time range."""
    relevant_words = [
        w.word for w in words
        if w.start <= end_time + 0.5 and w.end >= start_time - 0.5
    ]
    return " ".join(relevant_words)


def compute_ngram_repetition(words: List[ASRWord], n: int = 3, window_size: float = 10.0) -> float:
    """
    Compute n-gram repetition score across sliding windows.
    Returns average repetition score (0-100).
    """
    if len(words) < n * 2:
        return 0.0
    
    # Build text with timing
    text_segments = []
    current_window_start = words[0].start
    current_words = []
    
    for word in words:
        if word.start - current_window_start >= window_size:
            if current_words:
                text_segments.append(" ".join(current_words))
            current_window_start = word.start
            current_words = [word.word]
        else:
            current_words.append(word.word)
    
    if current_words:
        text_segments.append(" ".join(current_words))
    
    if len(text_segments) < 2:
        return 0.0
    
    # Compute n-gram overlap between consecutive windows
    from collections import Counter
    
    def get_ngrams(text: str, n: int) -> set[str]:
        words = text.lower().split()
        if len(words) < n:
            return set()
        return set(" ".join(words[i:i+n]) for i in range(len(words) - n + 1))
    
    repetition_scores = []
    for i in range(len(text_segments) - 1):
        ngrams1 = get_ngrams(text_segments[i], n)
        ngrams2 = get_ngrams(text_segments[i + 1], n)
        
        if not ngrams1 or not ngrams2:
            continue
            
        overlap = len(ngrams1 & ngrams2)
        total = len(ngrams1 | ngrams2)
        
        if total > 0:
            repetition_scores.append((overlap / total) * 100)
    
    return sum(repetition_scores) / len(repetition_scores) if repetition_scores else 0.0

