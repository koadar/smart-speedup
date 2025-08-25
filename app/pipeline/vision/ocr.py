"""
OCR detection and text extraction.
"""

from __future__ import annotations

import json
import numpy as np
from typing import List, Optional, Callable, Dict, Any

from ..schemas import OCRResult, PipelineConfig, DetectionRegion
from ..io import TempManager, get_file_hash
from .preprocessing import preprocess_for_ocr


def extract_text_from_video(
    video_path: str,
    config: PipelineConfig,
    temp_manager: TempManager,
    roi: Optional[DetectionRegion] = None,
    progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None
) -> List[OCRResult]:
    """
    Extract text from video frames using EasyOCR with caching and adaptive sampling.
    """
    import cv2
    import easyocr
    
    # Check cache
    video_hash = get_file_hash(video_path)
    roi_str = f"_{roi.x}_{roi.y}_{roi.width}_{roi.height}" if roi else "_noroi"
    cache_key = f"ocr_{video_hash}_{'-'.join(config.ocr_languages)}{roi_str}"
    
    if temp_manager.cache_exists(cache_key, ".json"):
        if progress_callback:
            progress_callback("ocr.cache_hit", {"cache_key": cache_key})
        
        cache_path = temp_manager.get_cache_path(cache_key, ".json")
        with open(cache_path, 'r') as f:
            cached_data = json.load(f)
        
        return [
            OCRResult(
                timestamp=r["timestamp"],
                text=r["text"],
                area_normalized=r["area_normalized"],
                confidence=r["confidence"],
                bbox=r.get("bbox")
            )
            for r in cached_data
        ]
    
    # Initialize EasyOCR
    try:
        import torch
        use_gpu = (
            config.gpu_ocr and 
            hasattr(torch.backends, "mps") and 
            torch.backends.mps.is_available()
        )
    except ImportError:
        use_gpu = False
    
    reader = easyocr.Reader(config.ocr_languages, gpu=use_gpu)
    
    if progress_callback:
        progress_callback("ocr.init", {
            "languages": config.ocr_languages,
            "gpu": use_gpu,
            "roi": roi is not None
        })
    
    # Process video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    
    # Adaptive sampling: start with base FPS, increase during writing detection
    current_fps = config.fps_ocr_base
    base_step = max(int(round(fps / current_fps)), 1)
    
    results = []
    frame_idx = 0
    
    # State for adaptive sampling
    writing_mode = False
    writing_boost_frames = 0
    
    while True:
        ret = cap.grab()
        if not ret:
            break
        
        # Determine if we should process this frame
        current_step = max(int(round(fps / current_fps)), 1)
        
        if frame_idx % current_step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            
            # Preprocess frame
            processed = preprocess_for_ocr(frame, config.ocr_upscale, roi)
            
            # Run OCR
            detections = reader.readtext(processed, detail=True, paragraph=True)
            
            frame_height, frame_width = (
                processed.shape[:2] if roi else frame.shape[:2]
            )
            frame_area = frame_width * frame_height
            
            frame_text_parts = []
            total_area = 0.0
            
            for detection in detections:
                if len(detection) >= 3:
                    bbox, text, confidence = detection[:3]
                elif len(detection) == 2:
                    bbox, text = detection
                    confidence = 0.5
                else:
                    continue
                
                text = text.strip()
                if not text or (confidence and confidence < 0.2):
                    continue
                
                frame_text_parts.append(text)
                
                # Calculate area
                try:
                    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                        if isinstance(bbox[0], (list, tuple)):
                            # Polygon format
                            pts = np.array(bbox, dtype=np.float32)
                            area = cv2.contourArea(pts)
                        else:
                            # Rectangle format
                            x, y, w, h = bbox
                            area = w * h
                    else:
                        area = 0.0
                except Exception:
                    area = 0.0
                
                total_area += area
            
            # Normalize area by frame size
            area_normalized = total_area / max(1.0, frame_area)
            
            if frame_text_parts:
                combined_text = " ".join(frame_text_parts)
                results.append(OCRResult(
                    timestamp=timestamp,
                    text=combined_text,
                    area_normalized=area_normalized,
                    confidence=1.0,  # Combined confidence
                    bbox=None  # Could store combined bbox if needed
                ))
                
                # Adaptive sampling: boost FPS when text is detected
                if not writing_mode and area_normalized > 0.05:
                    writing_mode = True
                    current_fps = config.fps_ocr_writing
                    writing_boost_frames = int(fps * 2)  # Boost for 2 seconds
                    
                    if progress_callback:
                        progress_callback("ocr.boost", {
                            "timestamp": timestamp,
                            "new_fps": current_fps
                        })
            
            # Decay writing boost
            if writing_mode:
                writing_boost_frames -= current_step
                if writing_boost_frames <= 0:
                    writing_mode = False
                    current_fps = config.fps_ocr_base
                    
                    if progress_callback:
                        progress_callback("ocr.normal", {
                            "timestamp": timestamp,
                            "fps": current_fps
                        })
            
            if progress_callback:
                progress_callback("ocr.frame", {
                    "timestamp": timestamp,
                    "text_length": len(frame_text_parts),
                    "area": area_normalized
                })
        
        frame_idx += 1
    
    cap.release()
    
    if progress_callback:
        progress_callback("ocr.done", {"results": len(results)})
    
    # Cache results
    cache_data = [
        {
            "timestamp": r.timestamp,
            "text": r.text,
            "area_normalized": r.area_normalized,
            "confidence": r.confidence,
            "bbox": r.bbox
        }
        for r in results
    ]
    
    cache_path = temp_manager.get_temp_path(f"ocr_cache_{cache_key}.json")
    with open(cache_path, 'w') as f:
        json.dump(cache_data, f, indent=2)
    
    temp_manager.copy_to_cache(cache_path, cache_key, ".json")
    
    return results


def extract_text_for_timerange(
    ocr_results: List[OCRResult],
    start_time: float,
    end_time: float,
    buffer_time: float = 1.0
) -> str:
    """Extract OCR text for a specific time range."""
    relevant_texts = [
        result.text for result in ocr_results
        if start_time - buffer_time <= result.timestamp <= end_time + buffer_time
    ]
    return " ".join(relevant_texts)

