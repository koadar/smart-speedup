#!/usr/bin/env python3
"""
smart_speedup.py — Hybrid detector (OCR + pen-stroke motion), verbose, normalization, fixed ffmpeg concat

Pipeline:
1) Detect "writing" via hybrid signal: max(OCR text area, edge_activity * α)
2) For each writing block, compute:
   - ASR↔OCR fuzzy match (after normalization)
   - Silence fraction via WebRTC VAD
   Keep block if (match >= repeat_thresh) OR (silence >= silence_thresh)
   (Or force all writing blocks with --force-speedup-on-writing)
3) Render with ffmpeg: trim → setpts reset → speed → normalize FPS → concat
   (audio uses atempo chain + aresample)

Open-source stack: faster-whisper, EasyOCR, OpenCV, WebRTC VAD, rapidfuzz, ffmpeg
"""

import os, sys, json, math, shutil, argparse, tempfile, subprocess, re, unicodedata
from typing import List, Tuple

import numpy as np
import cv2
import soundfile as sf
import webrtcvad
from rapidfuzz import fuzz
from tqdm import tqdm

# -------------------- shell utils -------------------- #
def run(cmd: List[str]) -> str:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{p.stderr}")
    return p.stdout

def ffprobe_duration(path: str) -> float:
    out = run([
        "ffprobe","-v","error",
        "-show_entries","format=duration",
        "-of","default=nokey=1:noprint_wrappers=1", path
    ])
    return float(out.strip())

def ffprobe_fps(path: str) -> float:
    out = run([
        "ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=avg_frame_rate",
        "-of","default=nokey=1:noprint_wrappers=1", path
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
        return 30.0  # safe default

def ensure_audio_pcm(input_video: str, out_wav: str, sr: int = 16000):
    run(["ffmpeg","-y","-i",input_video,"-ac","1","-ar",str(sr),"-vn",out_wav])

def seconds_to_ts(t: float) -> str:
    return f"{t:.6f}"

def chain_atempo(speed: float) -> List[float]:
    if abs(speed-1.0) < 1e-6: return []
    factors = []
    rem = speed
    if rem > 1.0:
        while rem > 2.0 + 1e-9:
            factors.append(2.0); rem /= 2.0
        factors.append(rem)
    else:
        while rem < 0.5 - 1e-9:
            factors.append(0.5); rem /= 0.5
        factors.append(rem)
    return factors

# -------------------- text normalization -------------------- #
_LMAP = {"0":"o","1":"l","2":"z","3":"e","4":"a","5":"s","6":"g","7":"t","8":"b","9":"g","@":"a","$":"s","|":"l","!":"i","€":"e"}
def normalize_text(s: str) -> str:
    if not s: return ""
    s = unicodedata.normalize("NFKC", s.lower())
    s = "".join(_LMAP.get(c, c) for c in s)
    s = re.sub(r"[^a-z0-9\s:]", " ", s)
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# -------------------- ASR (faster-whisper) -------------------- #
def transcribe_faster_whisper(input_video: str, tempdir: str, model_size: str, device: str, verbose: bool):
    from faster_whisper import WhisperModel
    audio_wav = os.path.join(tempdir, "audio_16k_mono.wav")
    ensure_audio_pcm(input_video, audio_wav, 16000)
    compute_type = "int8" if device != "cuda" else "int8_float16"
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(
        audio_wav,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
        word_timestamps=True
    )
    words = []
    for seg in segments:
        for w in seg.words:
            if w.word.strip():
                words.append((float(w.start), float(w.end), w.word.strip()))
    if verbose:
        print(f"[ASR] Words: {len(words)}")
    return words

# -------------------- WritingDetector (OCR + edges) -------------------- #
class WritingDetector:
    def __init__(self, fps_sample: float, min_stable: float, text_growth: float,
                 gpu_pref: bool, verbose: bool, ocr_upscale: float = 1.5):
        # EasyOCR GPU (MPS) if available; CPU is fine.
        try:
            import torch
            mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            use_gpu = bool(gpu_pref and mps_ok)
        except Exception:
            use_gpu = False
        import easyocr
        self.reader = easyocr.Reader(['en'], gpu=use_gpu)

        self.fps_sample = max(0.5, float(fps_sample))
        self.min_stable = float(min_stable)
        self.text_growth = float(text_growth)
        self.verbose = verbose
        self.ocr_upscale = float(ocr_upscale)

        # Motion (edge) fallback
        self.prev_edges = None
        self.edge_weight = 0.50  # α: weight for edge activity in hybrid signal

    def _preprocess(self, gray: np.ndarray) -> np.ndarray:
        # upscale -> CLAHE -> bilateral -> adaptive threshold
        if self.ocr_upscale != 1.0:
            gray = cv2.resize(gray, None, fx=self.ocr_upscale, fy=self.ocr_upscale, interpolation=cv2.INTER_CUBIC)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enh = clahe.apply(gray)
        enh = cv2.bilateralFilter(enh, 5, 50, 50)
        th  = cv2.adaptiveThreshold(enh,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,9)
        return th

    def _edge_activity(self, pre_bin: np.ndarray) -> float:
        # Canny edges -> difference vs previous -> normalized change ratio
        edges = cv2.Canny(pre_bin, 50, 150)
        if self.prev_edges is None or self.prev_edges.shape != edges.shape:
            self.prev_edges = edges
            return 0.0
        diff = cv2.absdiff(edges, self.prev_edges)
        self.prev_edges = edges
        change = float(np.count_nonzero(diff)) / float(edges.size)
        return change  # 0..~0.2 typical for handwriting strokes

    def detect(self, video_path: str):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(int(round(fps / self.fps_sample)), 1)

        prev_hybrid = 0.0
        last_hybrid = 0.0
        in_block = False
        block_start_ts = None
        stable_start = None

        blocks = []
        ocr_time_lines = []
        idx = 0
        with tqdm(total=(total // step) if total else 0, desc="OCR sampling", leave=False) as pbar:
            while True:
                ret = cap.grab()
                if not ret: break
                if idx % step == 0:
                    ok, frame = cap.retrieve()
                    if not ok: break
                    ts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000.0
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                    pre = self._preprocess(gray)
                    edge_act = self._edge_activity(pre)

                    results = self.reader.readtext(pre, detail=1, paragraph=True)
                    text = []
                    area_sum = 0.0
                    h, w = gray.shape[:2]
                    for r in results:
                        bbox = txt = conf = None
                        if isinstance(r, (list, tuple)):
                            if len(r) == 3: bbox, txt, conf = r
                            elif len(r) == 2: bbox, txt = r; conf = 0.5
                        s = (txt or "").strip()
                        if not s: continue
                        if conf is not None and conf < 0.2: continue
                        text.append(s)
                        try:
                            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4 and isinstance(bbox[0], (list, tuple)):
                                pts = np.array(bbox, dtype=np.float32)
                                area = cv2.contourArea(pts)
                            else:
                                x,y,w2,h2 = cv2.boundingRect(np.array(bbox, dtype=np.float32)) if bbox is not None else (0,0,0,0)
                                area = float(w2*h2)
                        except Exception:
                            area = 0.0
                        area_sum += float(area) / max(1.0, (w*h))

                    joined = " ".join(text)
                    if joined:
                        ocr_time_lines.append((ts, joined))
                        if self.verbose:
                            print(f"[OCR]  t={ts:.2f}s raw='{joined[:60]}' area={area_sum:.4f}")

                    # Hybrid signal: combine OCR area with edge motion
                    combined = max(area_sum, self.edge_weight * edge_act)
                    if self.verbose:
                        print(f"[EDGE] t={ts:.2f}s edge_act={edge_act:.4f} combined={combined:.4f} (area={area_sum:.4f})")

                    # Growth based on previous hybrid baseline
                    growth = (combined - prev_hybrid) / (prev_hybrid + 1e-6)

                    # Start a block when combined grows enough and is non-trivial
                    if growth > self.text_growth and combined > 0.001 and not in_block:
                        in_block = True
                        block_start_ts = ts
                        stable_start = None
                        if self.verbose:
                            print(f"[OCR]  ↑ writing start at {ts:.2f}s (growth={growth:.2f})")

                    # Stabilization: use hybrid signal to decide when writing pauses
                    if in_block:
                        if abs(combined - last_hybrid) < 0.02:
                            if stable_start is None:
                                stable_start = ts
                            elif (ts - stable_start) >= self.min_stable:
                                start = block_start_ts if block_start_ts is not None else max(0.0, ts - self.min_stable)
                                end = ts
                                if end - start >= 0.25:
                                    blocks.append((max(0.0,start), max(0.0,end)))
                                    if self.verbose:
                                        print(f"[OCR]  ✓ writing block {start:.2f}–{end:.2f}")
                                in_block = False
                                block_start_ts = None
                                stable_start = None

                    # update baselines
                    last_hybrid = combined
                    prev_hybrid = combined
                    pbar.update(1)
                idx += 1

        cap.release()
        return blocks, ocr_time_lines

# -------------------- VAD & helpers -------------------- #
def compute_vad_speech_ratio(wav_path: str):
    vad = webrtcvad.Vad(3)
    audio, sr = sf.read(wav_path)
    if audio.ndim > 1: audio = audio[:,0]
    pcm16 = (np.clip(audio, -1, 1)*32767).astype(np.int16).tobytes()
    frame_ms = 30
    bytes_per_frame = int(sr*(frame_ms/1000.0))*2
    total_frames = len(pcm16)//bytes_per_frame
    speech_flags=[]
    for i in range(total_frames):
        chunk = pcm16[i*bytes_per_frame:(i+1)*bytes_per_frame]
        speech_flags.append(1 if vad.is_speech(chunk, sr) else 0)
    return speech_flags, frame_ms/1000.0

def window_speech_fraction(speech_flags, frame_dur, start, end):
    i0 = int(start / frame_dur)
    i1 = min(int(math.ceil(end / frame_dur)), len(speech_flags))
    if i1 <= i0: return 0.0
    return sum(speech_flags[i0:i1]) / max(1, (i1-i0))

def merge_segments(segs: List[Tuple[float,float]], pad=0.0, min_gap=0.2, min_len=0.5):
    if not segs: return []
    segs = sorted([(s-pad, e+pad) for (s,e) in segs])
    merged=[]; cs,ce = segs[0]
    for s,e in segs[1:]:
        if s - ce <= min_gap: ce = max(ce,e)
        else:
            if ce - cs >= min_len: merged.append((max(0.0,cs), max(0.0,ce)))
            cs,ce = s,e
    if ce - cs >= min_len: merged.append((max(0.0,cs), max(0.0,ce)))
    return merged

def pick_speed(rep_score: float, sil_frac: float, max_speed: float):
    if sil_frac >= 0.85: return min(4.0, max_speed)
    if rep_score >= 85:  return min(3.0, max_speed)
    if rep_score >= 70:  return min(2.0, max_speed)
    return 1.0

def build_lowinfo_segments(blocks, ocr_lines, words, speech_flags, frame_dur,
                           repeat_thresh, silence_thresh, max_speed, verbose):
    out=[]
    for (ws,we) in blocks:
        ocr_joined_raw  = " ".join([line for (t,line) in ocr_lines if ws-1.0 <= t <= we+1.0])[:600]
        trans_joined_raw= " ".join([tok for (ts,te,tok) in words if ts <= we+0.5 and te >= ws-0.5])[:600]
        ocr_norm = normalize_text(ocr_joined_raw)
        asr_norm = normalize_text(trans_joined_raw)
        rep_score = fuzz.token_set_ratio(ocr_norm, asr_norm) if (ocr_norm and asr_norm) else 0.0
        sil_frac  = 1.0 - window_speech_fraction(speech_flags, frame_dur, ws, we)
        spd       = pick_speed(rep_score, sil_frac, max_speed)
        if verbose:
            print(f"[DECISION] {ws:.2f}–{we:.2f}s | match={rep_score:.1f} silence={sil_frac:.2f} → speed={spd:.1f}")
            if rep_score < repeat_thresh and sil_frac < silence_thresh:
                print(f"          ocr='{ocr_norm[:80]}'")
                print(f"          asr='{asr_norm[:80]}'")
        if rep_score >= repeat_thresh or sil_frac >= silence_thresh:
            out.append((ws,we,spd))
    if not out: return []
    out.sort()
    merged=[]; cs,ce,cv = out[0]
    for s,e,v in out[1:]:
        if abs(v-cv)<=0.25 and (s-ce)<=0.25: ce=e
        else: merged.append((cs,ce,cv)); cs,ce,cv = s,e,v
    merged.append((cs,ce,cv))
    return merged

# -------------------- render (fixed concat) -------------------- #
def render_speedmap_ffmpeg(input_video: str, output_video: str, segments_speed):
    duration = ffprobe_duration(input_video)
    src_fps  = max(1.0, ffprobe_fps(input_video))  # normalize chunks to source FPS

    # sanitize & sort
    cleaned = []
    for (s,e,sp) in segments_speed:
        s = max(0.0, min(s, duration))
        e = max(0.0, min(e, duration))
        if e - s > 1e-3:
            cleaned.append((s,e,float(sp)))
    cleaned.sort()
    segments_speed = cleaned

    # build complementary normal segments
    cuts=[]; cursor=0.0
    for (s,e,sp) in segments_speed:
        if s > cursor + 1e-6:
            cuts.append((cursor, s, 1.0))
        cuts.append((s, e, sp))
        cursor = e
    if cursor < duration - 1e-6:
        cuts.append((cursor, duration, 1.0))

    vf=[]; af=[]; vlabels=[]; alabels=[]
    for i,(s,e,sp) in enumerate(cuts):
        vlabel=f"v{i}"; alabel=f"a{i}"
        vf.append(
            f"[0:v]trim=start={seconds_to_ts(s)}:end={seconds_to_ts(e)},"
            f"setpts=PTS-STARTPTS,"
            f"setpts=(PTS)/{sp},"
            f"fps=fps={src_fps:.6f}[{vlabel}]"
        )
        vlabels.append(f"[{vlabel}]")

        chain = (
            f"[0:a]atrim=start={seconds_to_ts(s)}:end={seconds_to_ts(e)},"
            f"asetpts=PTS-STARTPTS"
        )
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
        "ffmpeg","-y","-i",input_video,
        "-filter_complex", filter_complex,
        "-map","[vout]","-map","[aout]",
        "-pix_fmt","yuv420p",
        "-vsync","cfr",
        "-movflags","+faststart",
        output_video
    ]
    run(cmd)

# -------------------- main -------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--tempdir", default=None)
    ap.add_argument("--whisper-model", default="tiny")
    ap.add_argument("--whisper-device", default="auto", choices=["auto","cpu","cuda"])
    ap.add_argument("--fps-ocr", type=float, default=5.0)
    ap.add_argument("--min-write", type=float, default=0.6)
    ap.add_argument("--repeat-thresh", type=float, default=70.0)
    ap.add_argument("--silence-thresh", type=float, default=0.75)
    ap.add_argument("--max-speed", type=float, default=3.0)
    ap.add_argument("--gpu-ocr", action="store_true")
    ap.add_argument("--text-growth", type=float, default=0.12)
    ap.add_argument("--force-speedup-on-writing", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--ocr-upscale", type=float, default=1.6)
    # NEW diagnostics & tuning
    ap.add_argument("--force-speed-entire", type=float, default=0.0,
                    help="If >0, speed the entire video by this factor (diagnostic)")
    ap.add_argument("--edge-weight", type=float, default=0.50,
                    help="Weight for edge (pen-stroke) activity in writing detector")
    args = ap.parse_args()

    tmp = args.tempdir or tempfile.mkdtemp(prefix="smart_speed_")
    os.makedirs(tmp, exist_ok=True)

    try:
        device = args.whisper_device if args.whisper_device != "auto" else "cpu"
        words = transcribe_faster_whisper(args.input, tmp, args.whisper_model, device, args.verbose)

        wd = WritingDetector(args.fps_ocr, args.min_write, args.text_growth, args.gpu_ocr, args.verbose, args.ocr_upscale)
        wd.edge_weight = float(args.edge_weight)
        writing_blocks, ocr_time_lines = wd.detect(args.input)
        if args.verbose:
            print(f"[OCR] writing blocks detected: {len(writing_blocks)}")
            for (s,e) in writing_blocks[:12]:
                print(f"      block {s:.2f}–{e:.2f}s")

        wav16 = os.path.join(tmp, "audio_16k_mono.wav")
        ensure_audio_pcm(args.input, wav16, 16000)
        speech_flags, frame_dur = compute_vad_speech_ratio(wav16)

        # ENTIRE VIDEO SPEED DIAGNOSTIC
        if args.force_speed_entire and args.force_speed_entire > 0:
            dur = ffprobe_duration(args.input)
            segments_speed = [(0.0, dur, float(args.force_speed_entire))]
            if args.verbose:
                print(f"[DIAG] Forcing ENTIRE video to {args.force_speed_entire:.2f}x")
            render_speedmap_ffmpeg(args.input, args.output, segments_speed)
            print("Done (entire-video speed test). Output:", args.output)
            return

        if args.force_speedup_on_writing:
            segments_speed = [(float(s), float(e), 2.5) for (s,e) in writing_blocks]
            if args.verbose:
                print(f"[FORCE] speeding {len(segments_speed)} blocks at 2.5x")
        else:
            segments_speed = build_lowinfo_segments(
                writing_blocks, ocr_time_lines, words, speech_flags, frame_dur,
                args.repeat_thresh, args.silence_thresh, args.max_speed, args.verbose
            )

        if not segments_speed:
            print("No low-information writing segments detected. Copying input to output.")
            shutil.copy2(args.input, args.output)
            return

        if args.verbose:
            print("[FINAL] segments to speed:")
            for s,e,v in segments_speed:
                print(f"        {s:.2f}–{e:.2f}s @ {v:.1f}x")

        render_speedmap_ffmpeg(args.input, args.output, segments_speed)
        with open(os.path.join(tmp, "segments_speed.json"), "w") as f:
            json.dump([[float(s),float(e),float(v)] for (s,e,v) in segments_speed], f, indent=2)
        print("Done. Output:", args.output)
    finally:
        if not args.tempdir:
            shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    main()

