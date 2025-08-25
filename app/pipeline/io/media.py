"""
Media I/O operations: probing, audio extraction, temp file management.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import shutil
import hashlib
from typing import Optional, Dict, Any
from pathlib import Path

from ..schemas import VideoInfo


def run_command(cmd: list[str]) -> str:
    """Run a command and return stdout or raise on error."""
    try:
        result = subprocess.run(
            cmd, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE, 
            text=True, 
            check=True
        )
        return result.stdout
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{e.stderr}") from e


def probe_video(video_path: str) -> VideoInfo:
    """Extract video metadata using ffprobe."""
    # Get duration
    duration_out = run_command([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=nokey=1:noprint_wrappers=1",
        video_path
    ])
    duration = float(duration_out.strip())
    
    # Get video stream info
    video_out = run_command([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate",
        "-of", "csv=p=0",
        video_path
    ])
    width, height, fps_str = video_out.strip().split(',')
    
    # Parse fps
    if '/' in fps_str:
        num, den = fps_str.split('/')
        fps = float(num) / float(den) if float(den) > 0 else 30.0
    else:
        fps = float(fps_str) if fps_str else 30.0
    
    # Check for audio
    try:
        run_command([
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_name",
            "-of", "default=nokey=1:noprint_wrappers=1",
            video_path
        ])
        has_audio = True
    except RuntimeError:
        has_audio = False
    
    return VideoInfo(
        duration=duration,
        fps=fps,
        width=int(width),
        height=int(height),
        has_audio=has_audio
    )


def extract_audio_pcm(video_path: str, output_path: str, sample_rate: int = 16000) -> None:
    """Extract audio as mono PCM WAV."""
    run_command([
        "ffmpeg", "-y", "-i", video_path,
        "-ac", "1", "-ar", str(sample_rate), "-vn",
        output_path
    ])


def get_file_hash(file_path: str) -> str:
    """Get SHA-256 hash of file for caching."""
    hasher = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]  # First 16 chars


class TempManager:
    """Manages temporary files and caching."""
    
    def __init__(self, cache_dir: Optional[str] = None, enable_cache: bool = True):
        self.enable_cache = enable_cache
        self.temp_dir = tempfile.mkdtemp(prefix="smart_speed_")
        
        if enable_cache:
            self.cache_dir = cache_dir or os.path.join(
                os.path.expanduser("~"), ".cache", "smart_speedup"
            )
            os.makedirs(self.cache_dir, exist_ok=True)
        else:
            self.cache_dir = None
            
        self.artifacts: Dict[str, str] = {}
    
    def get_cache_path(self, key: str, extension: str = "") -> Optional[str]:
        """Get cached file path if caching enabled."""
        if not self.enable_cache or not self.cache_dir:
            return None
        return os.path.join(self.cache_dir, f"{key}{extension}")
    
    def get_temp_path(self, name: str) -> str:
        """Get temporary file path."""
        path = os.path.join(self.temp_dir, name)
        self.artifacts[name] = path
        return path
    
    def cache_exists(self, key: str, extension: str = "") -> bool:
        """Check if cached file exists."""
        cache_path = self.get_cache_path(key, extension)
        return cache_path is not None and os.path.exists(cache_path)
    
    def copy_to_cache(self, source: str, key: str, extension: str = "") -> None:
        """Copy file to cache."""
        if not self.enable_cache:
            return
        cache_path = self.get_cache_path(key, extension)
        if cache_path:
            shutil.copy2(source, cache_path)
    
    def copy_from_cache(self, key: str, destination: str, extension: str = "") -> bool:
        """Copy file from cache if exists."""
        if not self.enable_cache:
            return False
        cache_path = self.get_cache_path(key, extension)
        if cache_path and os.path.exists(cache_path):
            shutil.copy2(cache_path, destination)
            return True
        return False
    
    def cleanup(self) -> None:
        """Clean up temporary directory."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()


def seconds_to_timestamp(seconds: float) -> str:
    """Convert seconds to ffmpeg timestamp format."""
    return f"{seconds:.6f}"


def chain_atempo_filters(speed: float) -> list[float]:
    """Generate atempo filter chain for speed changes."""
    if abs(speed - 1.0) < 1e-6:
        return []
    
    factors = []
    remaining = speed
    
    if remaining > 1.0:
        while remaining > 2.0 + 1e-9:
            factors.append(2.0)
            remaining /= 2.0
        factors.append(remaining)
    else:
        while remaining < 0.5 - 1e-9:
            factors.append(0.5)
            remaining /= 0.5
        factors.append(remaining)
    
    return factors

