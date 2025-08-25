"""
Enhanced smart speedup pipeline with all improvements.
"""

from __future__ import annotations

import json
import time
from typing import Optional, Callable, Dict, Any

from .schemas import PipelineConfig, PipelineResult, VideoInfo
from .io import TempManager, probe_video
from .asr import transcribe_audio
from .vision import WritingDetector
from .vad import analyze_speech_activity
from .decision import build_speed_segments, SpeedDecisionClassifier, create_synthetic_training_data
from .render import render_video_with_speedmap, export_edl


def process_video_enhanced(
    input_path: str,
    output_path: str,
    config: Optional[PipelineConfig] = None,
    progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None
) -> PipelineResult:
    """
    Enhanced video processing pipeline with all improvements.
    
    Features:
    - Modular architecture with caching
    - EMA smoothing and hysteresis
    - ROI detection and adaptive sampling
    - Advanced text matching and n-gram repetition
    - Per-segment feature export
    - Bounds checking and robustness
    - Performance optimizations
    """
    
    if config is None:
        config = PipelineConfig()
    
    start_time = time.time()
    cache_hits = 0
    cache_misses = 0
    
    with TempManager(enable_cache=config.enable_caching) as temp_manager:
        try:
            # Probe video
            if progress_callback:
                progress_callback("pipeline.start", {"input": input_path})
            
            video_info = probe_video(input_path)
            
            if progress_callback:
                progress_callback("pipeline.probe", {
                    "duration": video_info.duration,
                    "fps": video_info.fps,
                    "resolution": f"{video_info.width}x{video_info.height}"
                })
            
            # Handle forced entire-video speed
            if config.force_speed_entire > 0:
                if progress_callback:
                    progress_callback("pipeline.force_entire", {
                        "speed": config.force_speed_entire
                    })
                
                from .schemas import SpeedSegment, SegmentFeatures
                
                # Create a single segment covering the entire video
                fake_features = SegmentFeatures(
                    start=0.0,
                    end=video_info.duration,
                    ocr_area_mean=0.0,
                    ocr_area_max=0.0,
                    ocr_text_length=0,
                    edge_motion_mean=0.0,
                    edge_motion_max=0.0,
                    ssim_change_mean=0.0,
                    motion_variance=0.0,
                    silence_fraction=0.0,
                    speech_fraction=1.0,
                    asr_word_count=0,
                    asr_ocr_token_set_ratio=0.0,
                    asr_ocr_partial_ratio=0.0,
                    asr_ngram_repetition=0.0,
                    semantic_repetition=0.0,
                    hybrid_signal_mean=0.0,
                    hybrid_signal_growth=0.0,
                    is_static_slide=False,
                    is_intro_outro=False,
                    quality_score=1.0,
                    borderline_flag=False
                )
                
                speed_segments = [SpeedSegment(
                    start=0.0,
                    end=video_info.duration,
                    speed=config.force_speed_entire,
                    reason="forced_entire_video",
                    features=fake_features
                )]
                
                render_video_with_speedmap(
                    input_path, output_path, speed_segments, config, progress_callback
                )
                
                processing_time = time.time() - start_time
                
                return PipelineResult(
                    video_info=video_info,
                    writing_blocks=[],
                    speed_segments=speed_segments,
                    processing_time=processing_time,
                    artifacts=temp_manager.artifacts,
                    cache_hits=cache_hits,
                    cache_misses=cache_misses
                )
            
            # ASR: Transcribe audio
            if progress_callback:
                progress_callback("pipeline.asr_start", {})
            
            asr_words, detected_language = transcribe_audio(
                input_path, config, temp_manager, progress_callback
            )
            
            if temp_manager.cache_exists("asr", ".json"):
                cache_hits += 1
            else:
                cache_misses += 1
            
            if progress_callback:
                progress_callback("pipeline.asr_done", {
                    "words": len(asr_words),
                    "language": detected_language
                })
            
            # Vision: Writing detection with OCR and motion
            if progress_callback:
                progress_callback("pipeline.vision_start", {})
            
            detector = WritingDetector(config)
            writing_blocks, ocr_results, motion_history = detector.detect_writing_blocks(
                input_path, temp_manager, progress_callback
            )
            
            if temp_manager.cache_exists("ocr", ".json"):
                cache_hits += 1
            else:
                cache_misses += 1
            
            if progress_callback:
                progress_callback("pipeline.vision_done", {
                    "writing_blocks": len(writing_blocks),
                    "ocr_results": len(ocr_results),
                    "motion_frames": len(motion_history)
                })
            
            # VAD: Voice activity detection
            if progress_callback:
                progress_callback("pipeline.vad_start", {})
            
            speech_flags, vad_frame_duration = analyze_speech_activity(
                input_path, config, temp_manager, progress_callback
            )
            
            if temp_manager.cache_exists("vad", ".json"):
                cache_hits += 1
            else:
                cache_misses += 1
            
            if progress_callback:
                progress_callback("pipeline.vad_done", {
                    "speech_frames": sum(speech_flags),
                    "total_frames": len(speech_flags),
                    "speech_ratio": sum(speech_flags) / len(speech_flags) if speech_flags else 0
                })
            
            # Initialize ML classifier
            classifier = None
            if config.use_ml_classifier:
                try:
                    classifier = SpeedDecisionClassifier()
                    
                    # Try to train with synthetic data if no model exists and training enabled
                    if not classifier.is_trained and config.train_synthetic_data:
                        if progress_callback:
                            progress_callback("pipeline.ml_training", {"status": "synthetic_data"})
                        
                        synthetic_features, synthetic_labels = create_synthetic_training_data()
                        metrics = classifier.train_from_features(synthetic_features, synthetic_labels)
                        
                        if progress_callback:
                            progress_callback("pipeline.ml_trained", {
                                "accuracy": metrics.get("accuracy", 0),
                                "samples": metrics.get("train_samples", 0)
                            })
                    
                except Exception as e:
                    if progress_callback:
                        progress_callback("pipeline.ml_error", {"error": str(e)})
                    classifier = None
            
            # Decision: Build speed segments
            if progress_callback:
                progress_callback("pipeline.decision_start", {
                    "ml_classifier": classifier is not None and classifier.is_trained
                })
            
            speed_segments = build_speed_segments(
                writing_blocks,
                ocr_results,
                asr_words,
                motion_history,
                speech_flags,
                vad_frame_duration,
                config,
                video_info.duration,
                progress_callback,
                classifier
            )
            
            if progress_callback:
                progress_callback("pipeline.decision_done", {
                    "speed_segments": len(speed_segments),
                    "total_speedup_duration": sum(
                        s.end - s.start for s in speed_segments if s.speed > 1.0
                    )
                })
            
            # Save segment features if requested
            if config.save_artifacts:
                features_path = temp_manager.get_temp_path("segment_features.json")
                with open(features_path, 'w') as f:
                    json.dump([
                        {
                            "start": s.start,
                            "end": s.end,
                            "speed": s.speed,
                            "reason": s.reason,
                            "features": {
                                "ocr_area_mean": s.features.ocr_area_mean,
                                "edge_motion_mean": s.features.edge_motion_mean,
                                "silence_fraction": s.features.silence_fraction,
                                "asr_ocr_token_set_ratio": s.features.asr_ocr_token_set_ratio,
                                "asr_ngram_repetition": s.features.asr_ngram_repetition,
                                "quality_score": s.features.quality_score,
                                "borderline_flag": s.features.borderline_flag,
                                "is_static_slide": s.features.is_static_slide,
                                "is_intro_outro": s.features.is_intro_outro
                            }
                        }
                        for s in speed_segments
                    ], f, indent=2)
            
            # Render: Apply speed map
            if not speed_segments:
                if progress_callback:
                    progress_callback("pipeline.no_segments", {})
                
                # Copy input to output
                import shutil
                shutil.copy2(input_path, output_path)
            else:
                if progress_callback:
                    progress_callback("pipeline.render_start", {})
                
                render_video_with_speedmap(
                    input_path, output_path, speed_segments, config, progress_callback
                )
                
                # Export EDL if requested
                if config.save_artifacts:
                    edl_path = temp_manager.get_temp_path("edit_list.edl")
                    export_edl(speed_segments, edl_path, video_info.duration, "edl")
            
            processing_time = time.time() - start_time
            
            if progress_callback:
                progress_callback("pipeline.done", {
                    "processing_time": processing_time,
                    "cache_hits": cache_hits,
                    "cache_misses": cache_misses,
                    "output": output_path
                })
            
            return PipelineResult(
                video_info=video_info,
                writing_blocks=writing_blocks,
                speed_segments=speed_segments,
                processing_time=processing_time,
                artifacts=temp_manager.artifacts,
                cache_hits=cache_hits,
                cache_misses=cache_misses
            )
            
        except Exception as e:
            if progress_callback:
                progress_callback("pipeline.error", {
                    "error": str(e),
                    "processing_time": time.time() - start_time
                })
            raise
