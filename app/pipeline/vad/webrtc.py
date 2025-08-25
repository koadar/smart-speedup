"""
Voice Activity Detection using WebRTC VAD.
"""

from __future__ import annotations

import math
import json
from typing import List, Optional, Callable, Dict, Any

import numpy as np
import soundfile as sf
import webrtcvad

from ..schemas import PipelineConfig
from ..io import TempManager, get_file_hash, extract_audio_pcm, probe_video


def analyze_speech_activity(
    video_path: str,
    config: PipelineConfig,
    temp_manager: TempManager,
    progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None
) -> tuple[List[bool], float]:
    """
    Analyze speech activity using WebRTC VAD with caching.
    
    Returns:
        (speech_flags, frame_duration_seconds)
    """
    # Check cache
    video_hash = get_file_hash(video_path)
    cache_key = f"vad_{video_hash}_{config.vad_aggressiveness}_{config.audio_sample_rate}"
    
    if temp_manager.cache_exists(cache_key, ".json"):
        if progress_callback:
            progress_callback("vad.cache_hit", {"cache_key": cache_key})
        
        cache_path = temp_manager.get_cache_path(cache_key, ".json")
        with open(cache_path, 'r') as f:
            cached_data = json.load(f)
        
        return cached_data["speech_flags"], cached_data["frame_duration"]
    
    # Check if video has audio
    video_info = probe_video(video_path)
    if not video_info.has_audio:
        if progress_callback:
            progress_callback("vad.no_audio", {"message": "Video has no audio track"})
        # Return all silence for videos without audio
        frame_duration = 0.03  # 30ms frames
        total_frames = int(video_info.duration / frame_duration) + 1
        return [False] * total_frames, frame_duration
    
    # Extract audio
    audio_path = temp_manager.get_temp_path("vad_audio.wav")
    extract_audio_pcm(video_path, audio_path, config.audio_sample_rate)
    
    if progress_callback:
        progress_callback("vad.init", {
            "aggressiveness": config.vad_aggressiveness,
            "sample_rate": config.audio_sample_rate
        })
    
    # Initialize VAD
    vad = webrtcvad.Vad(config.vad_aggressiveness)
    
    # Load audio
    audio, sr = sf.read(audio_path)
    if audio.ndim > 1:
        audio = audio[:, 0]  # Take first channel
    
    # Convert to 16-bit PCM
    pcm16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
    
    # VAD frame parameters
    frame_ms = 30  # WebRTC VAD works with 10, 20, or 30ms frames
    bytes_per_frame = int(sr * (frame_ms / 1000.0)) * 2  # 2 bytes per sample (int16)
    total_frames = len(pcm16) // bytes_per_frame
    frame_duration = frame_ms / 1000.0
    
    # Process frames
    speech_flags = []
    
    for i in range(total_frames):
        start_byte = i * bytes_per_frame
        end_byte = start_byte + bytes_per_frame
        frame_bytes = pcm16[start_byte:end_byte]
        
        if len(frame_bytes) == bytes_per_frame:
            try:
                is_speech = vad.is_speech(frame_bytes, sr)
                speech_flags.append(is_speech)
            except Exception:
                # If VAD fails on this frame, assume no speech
                speech_flags.append(False)
        else:
            # Incomplete frame, assume no speech
            speech_flags.append(False)
        
        if progress_callback and i % 1000 == 0:
            progress_callback("vad.progress", {
                "frame": i,
                "total": total_frames,
                "speech_ratio": sum(speech_flags) / len(speech_flags) if speech_flags else 0
            })
    
    if progress_callback:
        progress_callback("vad.done", {
            "total_frames": len(speech_flags),
            "speech_frames": sum(speech_flags),
            "speech_ratio": sum(speech_flags) / len(speech_flags) if speech_flags else 0
        })
    
    # Cache results
    cache_data = {
        "speech_flags": speech_flags,
        "frame_duration": frame_duration
    }
    
    cache_path = temp_manager.get_temp_path(f"vad_cache_{cache_key}.json")
    with open(cache_path, 'w') as f:
        json.dump(cache_data, f, indent=2)
    
    temp_manager.copy_to_cache(cache_path, cache_key, ".json")
    
    return speech_flags, frame_duration


def compute_silence_fraction(
    speech_flags: List[bool],
    frame_duration: float,
    start_time: float,
    end_time: float
) -> float:
    """Compute silence fraction for a time window."""
    start_frame = int(start_time / frame_duration)
    end_frame = min(int(math.ceil(end_time / frame_duration)), len(speech_flags))
    
    if end_frame <= start_frame:
        return 1.0  # No frames = full silence
    
    window_flags = speech_flags[start_frame:end_frame]
    speech_count = sum(window_flags)
    total_count = len(window_flags)
    
    return 1.0 - (speech_count / total_count) if total_count > 0 else 1.0


def compute_speech_fraction(
    speech_flags: List[bool],
    frame_duration: float,
    start_time: float,
    end_time: float
) -> float:
    """Compute speech fraction for a time window."""
    return 1.0 - compute_silence_fraction(speech_flags, frame_duration, start_time, end_time)

