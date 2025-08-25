#!/usr/bin/env python3
"""
smart_speedup_core.py — Callable pipeline wrapper built from the single-file core.

This module keeps the same core logic as smart_speedup/smart_speedup.py but exposes a
callable function `process_video` suitable for use in a web app or CLI. It performs:

1) ASR via faster-whisper (with configurable model/device)
2) Hybrid writing detection (OCR area + edge-motion) with EasyOCR and OpenCV
3) VAD-based silence measurement (WebRTC VAD)
4) Decision: keep blocks if (ASR↔OCR match ≥ repeat_thresh) OR (silence ≥ silence_thresh)
5) Rendering with ffmpeg (per-cut trim/setpts/atempo/fps/concat)

All operations are free and local-first. ffmpeg must be installed on the host.
"""

from __future__ import annotations

import os
import json
import math
import tempfile
import shutil
import subprocess
import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, List, Tuple, Optional, Dict, Any

import numpy as np
import cv2
import soundfile as sf
import webrtcvad
from rapidfuzz import fuzz


# -------------------- types -------------------- #
@dataclass
class PipelineParams:
    whisper_model: str = "tiny"
    whisper_device: str = "cpu"  # one of: cpu, cuda
    fps_ocr: float = 5.0
    min_write: float = 0.6
    repeat_thresh: float = 70.0
    silence_thresh: float = 0.75
    max_speed: float = 3.0
    gpu_ocr: bool = False
    text_growth: float = 0.12
    ocr_upscale: float = 1.6
    edge_weight: float = 0.50
    force_speedup_on_writing: bool = False
    force_speed_entire: float = 0.0
    verbose: bool = False


ProgressCallback = Callable[[str, Dict[str, Any]], None]


# -------------------- shell utils -------------------- #
def run(cmd: List[str]) -> str:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{p.stderr}")
    return p.stdout


def ffprobe_duration(path: str) -> float:
    out = run([
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=nokey=1:noprint_wrappers=1",
        path,
    ])
    return float(out.strip())


def ffprobe_fps(path: str) -> float:
    out = run([
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate",
        "-of",
        "default=nokey=1:noprint_wrappers=1",
        path,
    ]).strip()
    if "/" in out:
        num, den = out.split("/")
        try:
            return float(num) / float(den)
        except Exception:
            pass
    try:
        return float(out)
    except Exception:
        return 30.0


def ensure_audio_pcm(input_video: str, out_wav: str, sr: int = 16000):
    run(["ffmpeg", "-y", "-i", input_video, "-ac", "1", "-ar", str(sr), "-vn", out_wav])


def seconds_to_ts(t: float) -> str:
    return f"{t:.6f}"


def chain_atempo(speed: float) -> List[float]:
    if abs(speed - 1.0) < 1e-6:
        return []
    factors: List[float] = []
    rem = speed
    if rem > 1.0:
        while rem > 2.0 + 1e-9:
            factors.append(2.0)
            rem /= 2.0
        factors.append(rem)
    else:
        while rem < 0.5 - 1e-9:
            factors.append(0.5)
            rem /= 0.5
        factors.append(rem)
    return factors


# -------------------- text normalization -------------------- #
_LMAP = {
    "0": "o",
    "1": "l",
    "2": "z",
    "3": "e",
    "4": "a",
    "5": "s",
    "6": "g",
    "7": "t",
    "8": "b",
    "9": "g",
    "@": "a",
    "$": "s",
    "|": "l",
    "!": "i",
    "€": "e",
}


def normalize_text(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s.lower())
    s = "".join(_LMAP.get(c, c) for c in s)
    s = re.sub(r"[^a-z0-9\s:]", " ", s)
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# -------------------- ASR (faster-whisper) -------------------- #
def transcribe_faster_whisper(
    input_video: str, tempdir: str, model_size: str, device: str, verbose: bool, progress: Optional[ProgressCallback]
):
    from faster_whisper import WhisperModel

    audio_wav = os.path.join(tempdir, "audio_16k_mono.wav")
    ensure_audio_pcm(input_video, audio_wav, 16000)
    compute_type = "int8" if device != "cuda" else "int8_float16"
    if progress:
        progress("asr.init", {"model": model_size, "device": device})
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(
        audio_wav,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
        word_timestamps=True,
    )
    words: List[Tuple[float, float, str]] = []
    for seg in segments:
        for w in seg.words:
            if w.word.strip():
                words.append((float(w.start), float(w.end), w.word.strip()))
    if verbose and progress:
        progress("asr.done", {"words": len(words)})
    return words


# -------------------- WritingDetector (OCR + edges) -------------------- #
class WritingDetector:
    def __init__(
        self,
        fps_sample: float,
        min_stable: float,
        text_growth: float,
        gpu_pref: bool,
        verbose: bool,
        ocr_upscale: float = 1.5,
    ):
        try:
            import torch

            mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            use_gpu = bool(gpu_pref and mps_ok)
        except Exception:
            use_gpu = False
        import easyocr

        self.reader = easyocr.Reader(["en"], gpu=use_gpu)

        self.fps_sample = max(0.5, float(fps_sample))
        self.min_stable = float(min_stable)
        self.text_growth = float(text_growth)
        self.verbose = verbose
        self.ocr_upscale = float(ocr_upscale)

        self.prev_edges = None
        self.edge_weight = 0.50

    def _preprocess(self, gray: np.ndarray) -> np.ndarray:
        if self.ocr_upscale != 1.0:
            gray = cv2.resize(
                gray, None, fx=self.ocr_upscale, fy=self.ocr_upscale, interpolation=cv2.INTER_CUBIC
            )
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enh = clahe.apply(gray)
        enh = cv2.bilateralFilter(enh, 5, 50, 50)
        th = cv2.adaptiveThreshold(
            enh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9
        )
        return th

    def _edge_activity(self, pre_bin: np.ndarray) -> float:
        edges = cv2.Canny(pre_bin, 50, 150)
        if self.prev_edges is None or self.prev_edges.shape != edges.shape:
            self.prev_edges = edges
            return 0.0
        diff = cv2.absdiff(edges, self.prev_edges)
        self.prev_edges = edges
        change = float(np.count_nonzero(diff)) / float(edges.size)
        return change

    def detect(self, video_path: str, progress: Optional[ProgressCallback] = None):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(int(round(fps / self.fps_sample)), 1)

        prev_hybrid = 0.0
        last_hybrid = 0.0
        in_block = False
        block_start_ts: Optional[float] = None
        stable_start: Optional[float] = None

        blocks: List[Tuple[float, float]] = []
        ocr_time_lines: List[Tuple[float, str]] = []
        idx = 0
        # Simple progress ticks every N frames sampled
        sample_count = (total // step) if total else 0
        if progress:
            progress("ocr.start", {"samples": sample_count})
        while True:
            ret = cap.grab()
            if not ret:
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                pre = self._preprocess(gray)
                edge_act = self._edge_activity(pre)

                results = self.reader.readtext(pre, detail=1, paragraph=True)
                text: List[str] = []
                area_sum = 0.0
                h, w = gray.shape[:2]
                for r in results:
                    bbox = txt = conf = None
                    if isinstance(r, (list, tuple)):
                        if len(r) == 3:
                            bbox, txt, conf = r
                        elif len(r) == 2:
                            bbox, txt = r
                            conf = 0.5
                    s = (txt or "").strip()
                    if not s:
                        continue
                    if conf is not None and conf < 0.2:
                        continue
                    text.append(s)
                    try:
                        if (
                            isinstance(bbox, (list, tuple))
                            and len(bbox) >= 4
                            and isinstance(bbox[0], (list, tuple))
                        ):
                            pts = np.array(bbox, dtype=np.float32)
                            area = cv2.contourArea(pts)
                        else:
                            x, y, w2, h2 = (
                                cv2.boundingRect(np.array(bbox, dtype=np.float32))
                                if bbox is not None
                                else (0, 0, 0, 0)
                            )
                            area = float(w2 * h2)
                    except Exception:
                        area = 0.0
                    area_sum += float(area) / max(1.0, (w * h))

                joined = " ".join(text)
                if joined:
                    ocr_time_lines.append((ts, joined))
                combined = max(area_sum, self.edge_weight * edge_act)

                # Growth based on previous hybrid baseline
                growth = (combined - prev_hybrid) / (prev_hybrid + 1e-6)

                # Start a block when combined grows enough and is non-trivial
                if growth > self.text_growth and combined > 0.001 and not in_block:
                    in_block = True
                    block_start_ts = ts
                    stable_start = None

                # Stabilization: use hybrid signal to decide when writing pauses
                if in_block:
                    if abs(combined - last_hybrid) < 0.02:
                        if stable_start is None:
                            stable_start = ts
                        elif (ts - stable_start) >= self.min_stable:
                            start = block_start_ts if block_start_ts is not None else max(0.0, ts - self.min_stable)
                            end = ts
                            if end - start >= 0.25:
                                blocks.append((max(0.0, start), max(0.0, end)))
                            in_block = False
                            block_start_ts = None
                            stable_start = None

                last_hybrid = combined
                prev_hybrid = combined
                if progress:
                    progress("ocr.tick", {"t": ts})
            idx += 1

        cap.release()
        if progress:
            progress("ocr.done", {"blocks": len(blocks), "lines": len(ocr_time_lines)})
        return blocks, ocr_time_lines


# -------------------- VAD & helpers -------------------- #
def compute_vad_speech_ratio(wav_path: str):
    vad = webrtcvad.Vad(3)
    audio, sr = sf.read(wav_path)
    if getattr(audio, "ndim", 1) > 1:
        audio = audio[:, 0]
    pcm16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
    frame_ms = 30
    bytes_per_frame = int(sr * (frame_ms / 1000.0)) * 2
    total_frames = len(pcm16) // bytes_per_frame
    speech_flags = []
    for i in range(total_frames):
        chunk = pcm16[i * bytes_per_frame : (i + 1) * bytes_per_frame]
        speech_flags.append(1 if vad.is_speech(chunk, sr) else 0)
    return speech_flags, frame_ms / 1000.0


def window_speech_fraction(speech_flags, frame_dur, start, end):
    i0 = int(start / frame_dur)
    i1 = min(int(math.ceil(end / frame_dur)), len(speech_flags))
    if i1 <= i0:
        return 0.0
    return sum(speech_flags[i0:i1]) / max(1, (i1 - i0))


def merge_segments(segs: List[Tuple[float, float]], pad=0.0, min_gap=0.2, min_len=0.5):
    if not segs:
        return []
    segs = sorted([(s - pad, e + pad) for (s, e) in segs])
    merged = []
    cs, ce = segs[0]
    for s, e in segs[1:]:
        if s - ce <= min_gap:
            ce = max(ce, e)
        else:
            if ce - cs >= min_len:
                merged.append((max(0.0, cs), max(0.0, ce)))
            cs, ce = s, e
    if ce - cs >= min_len:
        merged.append((max(0.0, cs), max(0.0, ce)))
    return merged


def pick_speed(rep_score: float, sil_frac: float, max_speed: float):
    if sil_frac >= 0.85:
        return min(4.0, max_speed)
    if rep_score >= 85:
        return min(3.0, max_speed)
    if rep_score >= 70:
        return min(2.0, max_speed)
    return 1.0


def build_lowinfo_segments(
    blocks,
    ocr_lines,
    words,
    speech_flags,
    frame_dur,
    repeat_thresh,
    silence_thresh,
    max_speed,
    verbose,
    progress: Optional[ProgressCallback],
):
    out = []
    for (ws, we) in blocks:
        ocr_joined_raw = " ".join([line for (t, line) in ocr_lines if ws - 1.0 <= t <= we + 1.0])[:600]
        trans_joined_raw = " ".join([tok for (ts, te, tok) in words if ts <= we + 0.5 and te >= ws - 0.5])[:600]
        ocr_norm = normalize_text(ocr_joined_raw)
        asr_norm = normalize_text(trans_joined_raw)
        rep_score = fuzz.token_set_ratio(ocr_norm, asr_norm) if (ocr_norm and asr_norm) else 0.0
        sil_frac = 1.0 - window_speech_fraction(speech_flags, frame_dur, ws, we)
        spd = pick_speed(rep_score, sil_frac, max_speed)
        if progress:
            progress(
                "decision.segment",
                {"start": ws, "end": we, "match": rep_score, "silence": sil_frac, "speed": spd},
            )
        if rep_score >= repeat_thresh or sil_frac >= silence_thresh:
            out.append((ws, we, spd))
    if not out:
        return []
    out.sort()
    merged = []
    cs, ce, cv = out[0]
    for s, e, v in out[1:]:
        if abs(v - cv) <= 0.25 and (s - ce) <= 0.25:
            ce = e
        else:
            merged.append((cs, ce, cv))
            cs, ce, cv = s, e, v
    merged.append((cs, ce, cv))
    return merged


# -------------------- render (fixed concat) -------------------- #
def render_speedmap_ffmpeg(input_video: str, output_video: str, segments_speed):
    duration = ffprobe_duration(input_video)
    src_fps = max(1.0, ffprobe_fps(input_video))

    cleaned = []
    for (s, e, sp) in segments_speed:
        s = max(0.0, min(s, duration))
        e = max(0.0, min(e, duration))
        if e - s > 1e-3:
            cleaned.append((s, e, float(sp)))
    cleaned.sort()
    segments_speed = cleaned

    cuts = []
    cursor = 0.0
    for (s, e, sp) in segments_speed:
        if s > cursor + 1e-6:
            cuts.append((cursor, s, 1.0))
        cuts.append((s, e, sp))
        cursor = e
    if cursor < duration - 1e-6:
        cuts.append((cursor, duration, 1.0))

    vf = []
    af = []
    vlabels = []
    alabels = []
    for i, (s, e, sp) in enumerate(cuts):
        vlabel = f"v{i}"
        alabel = f"a{i}"
        vf.append(
            f"[0:v]trim=start={seconds_to_ts(s)}:end={seconds_to_ts(e)},"
            f"setpts=PTS-STARTPTS,"
            f"setpts=(PTS)/{sp},"
            f"fps=fps={src_fps:.6f}[{vlabel}]"
        )
        vlabels.append(f"[{vlabel}]")

        chain = f"[0:a]atrim=start={seconds_to_ts(s)}:end={seconds_to_ts(e)},asetpts=PTS-STARTPTS"
        for fct in chain_atempo(sp):
            chain += f",atempo={fct:.6f}"
        chain += ",aresample=async=1:min_hard_comp=0.100:first_pts=0"
        chain += f"[{alabel}]"
        af.append(chain)
        alabels.append(f"[{alabel}]")

    vcat = "".join(vlabels) + f"concat=n={len(cuts)}:v=1:a=0[vout]"
    acat = "".join(alabels) + f"concat=n={len(cuts)}:v=0:a=1[aout]"
    filter_complex = ";".join(vf + af + [vcat, acat])

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_video,
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-pix_fmt",
        "yuv420p",
        "-vsync",
        "cfr",
        "-movflags",
        "+faststart",
        output_video,
    ]
    run(cmd)


# -------------------- main callable -------------------- #
def process_video(
    input_path: str,
    output_path: str,
    params: Optional[PipelineParams] = None,
    progress: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """
    Run the pipeline end-to-end. Returns a dict with keys:
      - segments_speed: List[(start, end, speed)] applied
      - writing_blocks: List[(start, end)] detected blocks
      - duration: float
      - artifacts: dict with paths
    """
    if params is None:
        params = PipelineParams()

    tmp = tempfile.mkdtemp(prefix="smart_speed_")
    os.makedirs(tmp, exist_ok=True)
    artifacts: Dict[str, str] = {}
    try:
        # Transcribe
        device = params.whisper_device
        words = transcribe_faster_whisper(
            input_path, tmp, params.whisper_model, device, params.verbose, progress
        )

        # Writing detection
        wd = WritingDetector(
            params.fps_ocr,
            params.min_write,
            params.text_growth,
            params.gpu_ocr,
            params.verbose,
            params.ocr_upscale,
        )
        wd.edge_weight = float(params.edge_weight)
        writing_blocks, ocr_time_lines = wd.detect(input_path, progress)

        # VAD
        wav16 = os.path.join(tmp, "audio_16k_mono.wav")
        ensure_audio_pcm(input_path, wav16, 16000)
        speech_flags, frame_dur = compute_vad_speech_ratio(wav16)
        artifacts["audio_wav16"] = wav16

        # Entire-video diagnostic
        if params.force_speed_entire and params.force_speed_entire > 0:
            dur = ffprobe_duration(input_path)
            segments_speed = [(0.0, dur, float(params.force_speed_entire))]
            if progress:
                progress("render.entire", {"speed": params.force_speed_entire})
            render_speedmap_ffmpeg(input_path, output_path, segments_speed)
            return {
                "segments_speed": segments_speed,
                "writing_blocks": writing_blocks,
                "duration": dur,
                "artifacts": artifacts,
            }

        # Decision
        if params.force_speedup_on_writing:
            segments_speed = [(float(s), float(e), 2.5) for (s, e) in writing_blocks]
            if progress:
                progress("decision.force", {"segments": len(segments_speed)})
        else:
            segments_speed = build_lowinfo_segments(
                writing_blocks,
                ocr_time_lines,
                words,
                speech_flags,
                frame_dur,
                params.repeat_thresh,
                params.silence_thresh,
                params.max_speed,
                params.verbose,
                progress,
            )

        if not segments_speed:
            # No segments to speed; just copy
            shutil.copy2(input_path, output_path)
            dur = ffprobe_duration(input_path)
            if progress:
                progress("render.copy", {"reason": "no_segments"})
            return {
                "segments_speed": [],
                "writing_blocks": writing_blocks,
                "duration": dur,
                "artifacts": artifacts,
            }

        # Render
        if progress:
            progress("render.start", {"segments": len(segments_speed)})
        render_speedmap_ffmpeg(input_path, output_path, segments_speed)
        dur = ffprobe_duration(input_path)
        seg_json_path = os.path.join(tmp, "segments_speed.json")
        with open(seg_json_path, "w") as f:
            json.dump([[float(s), float(e), float(v)] for (s, e, v) in segments_speed], f, indent=2)
        artifacts["segments_json"] = seg_json_path
        if progress:
            progress("render.done", {"output": output_path})
        return {
            "segments_speed": segments_speed,
            "writing_blocks": writing_blocks,
            "duration": dur,
            "artifacts": artifacts,
        }
    finally:
        # Keep temp for debugging? We remove to save space. Caller can persist artifacts they need.
        shutil.rmtree(tmp, ignore_errors=True)


__all__ = [
    "PipelineParams",
    "process_video",
]



