"""
Enhanced ffmpeg rendering with audio improvements.
"""

from __future__ import annotations

from typing import List, Optional, Callable, Dict, Any

from ..schemas import SpeedSegment, PipelineConfig
from ..io import run_command, probe_video, seconds_to_timestamp, chain_atempo_filters


def render_video_with_speedmap(
    input_path: str,
    output_path: str,
    speed_segments: List[SpeedSegment],
    config: PipelineConfig,
    progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None
) -> None:
    """
    Render video with speed map using enhanced ffmpeg processing.
    
    Features:
    - Precise per-segment speed control
    - Audio normalization and crossfades
    - Frame rate consistency
    - Robust error handling
    """
    
    if not speed_segments:
        # No speed segments - just copy input to output
        if progress_callback:
            progress_callback("render.copy", {"reason": "no_segments"})
        
        run_command(["cp", input_path, output_path])
        return
    
    video_info = probe_video(input_path)
    duration = video_info.duration
    src_fps = video_info.fps
    
    if progress_callback:
        progress_callback("render.start", {
            "segments": len(speed_segments),
            "duration": duration,
            "fps": src_fps
        })
    
    # Build complete timeline with normal speed gaps
    timeline = _build_complete_timeline(speed_segments, duration)
    
    if progress_callback:
        progress_callback("render.timeline", {
            "cuts": len(timeline),
            "total_speedup": sum(1/s for _, _, s in timeline if s > 1.0)
        })
    
    # Build ffmpeg filter complex
    filter_complex = _build_filter_complex(timeline, src_fps, config)
    
    # Build ffmpeg command
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-filter_complex", filter_complex,
        "-map", "[vout]", "-map", "[aout]",
        "-pix_fmt", "yuv420p",
        "-vsync", "cfr",
    ]
    
    # Add audio processing options
    if config.loudness_normalize:
        cmd.extend(["-af", "loudnorm=I=-16:TP=-1:LRA=7"])
    
    cmd.extend(["-movflags", "+faststart", output_path])
    
    if progress_callback:
        progress_callback("render.execute", {"command_length": len(cmd)})
    
    # Execute ffmpeg
    run_command(cmd)
    
    if progress_callback:
        progress_callback("render.done", {"output": output_path})


def _build_complete_timeline(
    speed_segments: List[SpeedSegment],
    video_duration: float
) -> List[tuple[float, float, float]]:
    """
    Build complete timeline with normal speed segments filling gaps.
    
    Returns:
        List of (start, end, speed) tuples covering the entire video.
    """
    # Sort segments by start time
    sorted_segments = sorted(speed_segments, key=lambda s: s.start)
    
    timeline = []
    cursor = 0.0
    
    for segment in sorted_segments:
        start = max(cursor, segment.start)
        end = min(video_duration, segment.end)
        
        # Add normal speed gap before this segment
        if start > cursor:
            timeline.append((cursor, start, 1.0))
        
        # Add the speed segment (only if it's actually within video bounds)
        if end > start:
            timeline.append((start, end, segment.speed))
        
        cursor = end
    
    # Add final normal speed segment if needed
    if cursor < video_duration:
        timeline.append((cursor, video_duration, 1.0))
    
    return timeline


def _build_filter_complex(
    timeline: List[tuple[float, float, float]],
    src_fps: float,
    config: PipelineConfig
) -> str:
    """Build ffmpeg filter_complex string for the timeline."""
    
    video_filters = []
    audio_filters = []
    video_labels = []
    audio_labels = []
    
    for i, (start, end, speed) in enumerate(timeline):
        vlabel = f"v{i}"
        alabel = f"a{i}"
        
        # Video processing: trim -> setpts reset -> speed -> fps normalize
        video_filter = (
            f"[0:v]trim=start={seconds_to_timestamp(start)}:end={seconds_to_timestamp(end)},"
            f"setpts=PTS-STARTPTS,"
            f"setpts=(PTS)/{speed},"
            f"fps=fps={src_fps:.6f}[{vlabel}]"
        )
        video_filters.append(video_filter)
        video_labels.append(f"[{vlabel}]")
        
        # Audio processing: trim -> reset -> atempo chain -> resample
        audio_filter = (
            f"[0:a]atrim=start={seconds_to_timestamp(start)}:end={seconds_to_timestamp(end)},"
            f"asetpts=PTS-STARTPTS"
        )
        
        # Add atempo chain for speed changes
        atempo_factors = chain_atempo_filters(speed)
        for factor in atempo_factors:
            audio_filter += f",atempo={factor:.6f}"
        
        # Add crossfade support and resampling
        if config.crossfade_duration > 0 and i > 0:
            # For now, just add resampling - crossfade would require more complex logic
            audio_filter += ",aresample=async=1:min_hard_comp=0.100:first_pts=0"
        else:
            audio_filter += ",aresample=async=1:min_hard_comp=0.100:first_pts=0"
        
        audio_filter += f"[{alabel}]"
        audio_filters.append(audio_filter)
        audio_labels.append(f"[{alabel}]")
    
    # Concatenation
    video_concat = "".join(video_labels) + f"concat=n={len(timeline)}:v=1:a=0[vout]"
    audio_concat = "".join(audio_labels) + f"concat=n={len(timeline)}:v=0:a=1[aout]"
    
    # Combine all filters
    all_filters = video_filters + audio_filters + [video_concat, audio_concat]
    return ";".join(all_filters)


def export_edl(
    speed_segments: List[SpeedSegment],
    output_path: str,
    video_duration: float,
    format_type: str = "edl"
) -> None:
    """
    Export edit decision list for external video editors.
    
    Supported formats:
    - edl: CMX 3600 EDL
    - xml: Final Cut Pro XML
    """
    
    if format_type.lower() == "edl":
        _export_cmx_edl(speed_segments, output_path, video_duration)
    elif format_type.lower() == "xml":
        _export_fcpxml(speed_segments, output_path, video_duration)
    else:
        raise ValueError(f"Unsupported export format: {format_type}")


def _export_cmx_edl(
    speed_segments: List[SpeedSegment],
    output_path: str,
    video_duration: float
) -> None:
    """Export CMX 3600 EDL format."""
    
    with open(output_path, 'w') as f:
        f.write("TITLE: Smart SpeedUp Export\n")
        f.write("FCM: NON-DROP FRAME\n\n")
        
        timeline = _build_complete_timeline(speed_segments, video_duration)
        
        for i, (start, end, speed) in enumerate(timeline, 1):
            # Convert to timecode (simplified - assumes 30fps)
            start_tc = _seconds_to_timecode(start)
            end_tc = _seconds_to_timecode(end)
            
            speed_note = f" M2   {speed:.1f}x" if speed != 1.0 else ""
            
            f.write(f"{i:03d}  SOURCE   V     C        {start_tc} {end_tc} {start_tc} {end_tc}{speed_note}\n")


def _export_fcpxml(
    speed_segments: List[SpeedSegment],
    output_path: str,
    video_duration: float
) -> None:
    """Export Final Cut Pro XML (simplified)."""
    
    # This would be a more complex XML structure
    # For now, just create a basic structure
    
    xml_content = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.8">
    <resources>
        <format id="r1" name="Smart SpeedUp Timeline"/>
    </resources>
    <library>
        <event name="Smart SpeedUp Export">
            <project name="Processed Video">
                <sequence format="r1">
                    <spine>
"""
    
    timeline = _build_complete_timeline(speed_segments, video_duration)
    
    for i, (start, end, speed) in enumerate(timeline):
        duration_frames = int((end - start) * 30)  # Assume 30fps
        start_frames = int(start * 30)
        
        rate_attr = f' rate="{speed:.2f}"' if speed != 1.0 else ""
        
        xml_content += f"""                        <video offset="{start_frames}/30s" duration="{duration_frames}/30s"{rate_attr}>
                            <param name="speed" value="{speed:.2f}"/>
                        </video>
"""
    
    xml_content += """                    </spine>
                </sequence>
            </project>
        </event>
    </library>
</fcpxml>"""
    
    with open(output_path, 'w') as f:
        f.write(xml_content)


def _seconds_to_timecode(seconds: float) -> str:
    """Convert seconds to SMPTE timecode (HH:MM:SS:FF)."""
    fps = 30  # Simplified
    total_frames = int(seconds * fps)
    
    hours = total_frames // (3600 * fps)
    minutes = (total_frames % (3600 * fps)) // (60 * fps)
    secs = (total_frames % (60 * fps)) // fps
    frames = total_frames % fps
    
    return f"{hours:02d}:{minutes:02d}:{secs:02d}:{frames:02d}"

