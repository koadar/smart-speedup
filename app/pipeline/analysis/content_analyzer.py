"""
AI-powered content analysis for automatic summarization and chapter generation.
"""

from __future__ import annotations

import re
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from collections import defaultdict, Counter

try:
    from transformers import pipeline, AutoTokenizer, AutoModel
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from ..schemas import ASRWord, OCRResult, SpeedSegment


@dataclass
class TopicSegment:
    """A segment representing a coherent topic."""
    start_time: float
    end_time: float
    title: str
    summary: str
    keywords: List[str]
    importance_score: float
    content_type: str  # 'explanation', 'example', 'derivation', 'recap'
    difficulty_level: int  # 1-5 scale


@dataclass
class ContentChapter:
    """A chapter containing multiple related topic segments."""
    title: str
    start_time: float
    end_time: float
    topics: List[TopicSegment]
    summary: str
    key_concepts: List[str]
    estimated_complexity: float


@dataclass
class ContentAnalysis:
    """Complete content analysis of a lecture video."""
    total_duration: float
    chapters: List[ContentChapter]
    key_terms: Dict[str, int]  # term -> frequency
    difficulty_progression: List[float]  # complexity over time
    recommended_review_points: List[float]  # timestamps for review
    executive_summary: str


class ContentAnalyzer:
    """
    AI-powered content analyzer for educational videos.
    
    Features:
    - Automatic chapter detection
    - Topic summarization
    - Keyword extraction
    - Difficulty analysis
    - Review point recommendation
    """
    
    def __init__(self):
        self.summarizer = None
        self.classifier = None
        self.embedder = None
        self.tokenizer = None
        self.is_initialized = False
    
    def initialize(self):
        """Initialize NLP models."""
        if not TRANSFORMERS_AVAILABLE:
            print("Warning: Transformers not available, using fallback methods")
            self.is_initialized = False
            return
        
        try:
            # Summarization model
            self.summarizer = pipeline(
                "summarization",
                model="facebook/bart-large-cnn",
                device=0 if torch.cuda.is_available() else -1
            )
            
            # Text classification for content type
            self.classifier = pipeline(
                "text-classification",
                model="microsoft/DialoGPT-medium",
                device=0 if torch.cuda.is_available() else -1
            )
            
            # Sentence embedder for topic segmentation
            self.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
            self.embedder = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
            
            self.is_initialized = True
            
        except Exception as e:
            print(f"Warning: Could not initialize content analyzer: {e}")
            self.is_initialized = False
    
    def analyze_content(
        self,
        asr_words: List[ASRWord],
        ocr_results: List[OCRResult],
        speed_segments: List[SpeedSegment],
        video_duration: float
    ) -> ContentAnalysis:
        """
        Perform comprehensive content analysis.
        
        Args:
            asr_words: Transcribed speech with timestamps
            ocr_results: OCR text with timestamps
            speed_segments: Detected speed-up segments
            video_duration: Total video duration
        
        Returns:
            Complete content analysis
        """
        
        # Extract text content
        transcript = self._extract_transcript(asr_words)
        visual_content = self._extract_visual_content(ocr_results)
        
        # Detect topic boundaries
        topic_segments = self._detect_topic_segments(asr_words, ocr_results)
        
        # Group topics into chapters
        chapters = self._group_into_chapters(topic_segments)
        
        # Analyze difficulty progression
        difficulty_progression = self._analyze_difficulty_progression(asr_words, ocr_results)
        
        # Extract key terms
        key_terms = self._extract_key_terms(transcript, visual_content)
        
        # Find review points
        review_points = self._recommend_review_points(
            topic_segments, difficulty_progression, speed_segments
        )
        
        # Generate executive summary
        executive_summary = self._generate_executive_summary(chapters, key_terms)
        
        return ContentAnalysis(
            total_duration=video_duration,
            chapters=chapters,
            key_terms=key_terms,
            difficulty_progression=difficulty_progression,
            recommended_review_points=review_points,
            executive_summary=executive_summary
        )
    
    def _extract_transcript(self, asr_words: List[ASRWord]) -> str:
        """Extract clean transcript from ASR words."""
        words = [word.word for word in asr_words]
        return ' '.join(words)
    
    def _extract_visual_content(self, ocr_results: List[OCRResult]) -> str:
        """Extract and combine visual text content."""
        texts = []
        for ocr in ocr_results:
            if ocr.text and len(ocr.text.strip()) > 2:
                texts.append(ocr.text.strip())
        
        return ' '.join(texts)
    
    def _detect_topic_segments(
        self, 
        asr_words: List[ASRWord], 
        ocr_results: List[OCRResult]
    ) -> List[TopicSegment]:
        """
        Detect coherent topic segments using text analysis.
        """
        
        # Create sliding windows of text
        window_size = 30.0  # 30 seconds
        overlap = 15.0      # 15 seconds overlap
        
        segments = []
        current_time = 0.0
        
        while current_time < (asr_words[-1].end if asr_words else 0):
            start_time = current_time
            end_time = current_time + window_size
            
            # Extract text in window
            window_asr = [w for w in asr_words if start_time <= w.start <= end_time]
            window_ocr = [o for o in ocr_results if start_time <= o.timestamp <= end_time]
            
            if not window_asr:
                current_time += overlap
                continue
            
            # Analyze window content
            window_text = ' '.join([w.word for w in window_asr])
            visual_text = ' '.join([o.text for o in window_ocr if o.text])
            
            # Generate topic segment
            topic = self._analyze_text_window(
                window_text, visual_text, start_time, end_time
            )
            
            if topic:
                segments.append(topic)
            
            current_time += overlap
        
        # Merge similar adjacent segments
        return self._merge_similar_segments(segments)
    
    def _analyze_text_window(
        self, 
        asr_text: str, 
        visual_text: str, 
        start_time: float, 
        end_time: float
    ) -> Optional[TopicSegment]:
        """Analyze a text window to create a topic segment."""
        
        if len(asr_text.strip()) < 20:  # Too little content
            return None
        
        # Extract keywords
        keywords = self._extract_keywords(asr_text + ' ' + visual_text)
        
        # Determine content type
        content_type = self._classify_content_type(asr_text)
        
        # Calculate importance score
        importance_score = self._calculate_importance_score(asr_text, visual_text, keywords)
        
        # Estimate difficulty
        difficulty_level = self._estimate_difficulty(asr_text, visual_text)
        
        # Generate title
        title = self._generate_segment_title(keywords, content_type)
        
        # Generate summary
        summary = self._generate_summary(asr_text, max_length=100)
        
        return TopicSegment(
            start_time=start_time,
            end_time=end_time,
            title=title,
            summary=summary,
            keywords=keywords,
            importance_score=importance_score,
            content_type=content_type,
            difficulty_level=difficulty_level
        )
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract important keywords from text."""
        
        # Clean text
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        words = text.split()
        
        # Remove stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'this', 'that', 'these', 'those', 'i', 'you',
            'he', 'she', 'it', 'we', 'they', 'is', 'are', 'was', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'can', 'so', 'now',
            'here', 'there', 'what', 'when', 'where', 'why', 'how', 'um', 'uh'
        }
        
        # Filter words
        keywords = [w for w in words if len(w) > 2 and w not in stop_words]
        
        # Count frequency
        word_counts = Counter(keywords)
        
        # Get top keywords
        top_keywords = [word for word, count in word_counts.most_common(10) if count > 1]
        
        return top_keywords[:5]  # Top 5 keywords
    
    def _classify_content_type(self, text: str) -> str:
        """Classify the type of content."""
        
        text_lower = text.lower()
        
        # Pattern matching for content types
        if any(phrase in text_lower for phrase in ['for example', 'let\'s say', 'consider', 'suppose']):
            return 'example'
        elif any(phrase in text_lower for phrase in ['proof', 'derive', 'show that', 'demonstrate']):
            return 'derivation'
        elif any(phrase in text_lower for phrase in ['recap', 'summary', 'to summarize', 'in conclusion']):
            return 'recap'
        elif any(phrase in text_lower for phrase in ['question', 'problem', 'exercise', 'solve']):
            return 'problem'
        else:
            return 'explanation'
    
    def _calculate_importance_score(
        self, 
        asr_text: str, 
        visual_text: str, 
        keywords: List[str]
    ) -> float:
        """Calculate importance score for a segment."""
        
        score = 0.0
        
        # Length factor
        score += min(1.0, len(asr_text) / 500)  # Normalize to 500 chars
        
        # Visual content bonus
        if visual_text:
            score += 0.3
        
        # Keyword density
        if keywords:
            keyword_density = len(keywords) / max(1, len(asr_text.split()))
            score += min(0.5, keyword_density * 10)
        
        # Technical terms bonus
        technical_indicators = ['equation', 'formula', 'theorem', 'proof', 'algorithm']
        if any(term in asr_text.lower() for term in technical_indicators):
            score += 0.4
        
        return min(1.0, score)
    
    def _estimate_difficulty(self, asr_text: str, visual_text: str) -> int:
        """Estimate difficulty level (1-5 scale)."""
        
        difficulty = 1
        
        # Word complexity
        complex_words = len([w for w in asr_text.split() if len(w) > 8])
        word_ratio = complex_words / max(1, len(asr_text.split()))
        difficulty += min(2, int(word_ratio * 10))
        
        # Technical terms
        technical_terms = ['integral', 'derivative', 'matrix', 'algorithm', 'theorem']
        if any(term in asr_text.lower() for term in technical_terms):
            difficulty += 1
        
        # Mathematical symbols in visual content
        if visual_text and any(char in visual_text for char in '∫∑∂∇αβγδπ'):
            difficulty += 1
        
        return min(5, difficulty)
    
    def _generate_segment_title(self, keywords: List[str], content_type: str) -> str:
        """Generate a descriptive title for the segment."""
        
        if not keywords:
            return f"{content_type.title()} Segment"
        
        # Use top keywords
        main_keyword = keywords[0].title() if keywords else "Topic"
        
        if content_type == 'example':
            return f"{main_keyword} Example"
        elif content_type == 'derivation':
            return f"{main_keyword} Proof"
        elif content_type == 'problem':
            return f"{main_keyword} Problem"
        else:
            return f"{main_keyword} Discussion"
    
    def _generate_summary(self, text: str, max_length: int = 100) -> str:
        """Generate a summary of the text."""
        
        if not self.is_initialized or not self.summarizer:
            # Fallback: extract first sentence
            sentences = re.split(r'[.!?]+', text)
            return sentences[0][:max_length] + '...' if sentences and sentences[0] else ""
        
        try:
            # Use transformer model for summarization
            summary = self.summarizer(
                text, 
                max_length=max_length, 
                min_length=20, 
                do_sample=False
            )
            return summary[0]['summary_text']
            
        except Exception:
            # Fallback to simple extraction
            sentences = re.split(r'[.!?]+', text)
            return sentences[0][:max_length] + '...' if sentences and sentences[0] else ""
    
    def _merge_similar_segments(self, segments: List[TopicSegment]) -> List[TopicSegment]:
        """Merge similar adjacent segments."""
        
        if not segments:
            return []
        
        merged = [segments[0]]
        
        for current in segments[1:]:
            last = merged[-1]
            
            # Check similarity
            common_keywords = set(current.keywords) & set(last.keywords)
            similarity = len(common_keywords) / max(1, len(set(current.keywords) | set(last.keywords)))
            
            # Merge if similar and close in time
            if (similarity > 0.3 and 
                current.start_time - last.end_time < 10.0 and  # Less than 10 seconds gap
                current.content_type == last.content_type):
                
                # Merge segments
                last.end_time = current.end_time
                last.keywords = list(set(last.keywords + current.keywords))
                last.summary += f" {current.summary}"
                last.importance_score = max(last.importance_score, current.importance_score)
            else:
                merged.append(current)
        
        return merged
    
    def _group_into_chapters(self, segments: List[TopicSegment]) -> List[ContentChapter]:
        """Group topic segments into logical chapters."""
        
        if not segments:
            return []
        
        chapters = []
        current_chapter_segments = [segments[0]]
        chapter_start = segments[0].start_time
        
        for segment in segments[1:]:
            # Check if we should start a new chapter
            should_split = (
                segment.start_time - current_chapter_segments[-1].end_time > 120.0 or  # 2 min gap
                len(current_chapter_segments) >= 5 or  # Max 5 segments per chapter
                segment.difficulty_level > current_chapter_segments[-1].difficulty_level + 1  # Difficulty jump
            )
            
            if should_split:
                # Finish current chapter
                chapter = self._create_chapter(current_chapter_segments, chapter_start)
                chapters.append(chapter)
                
                # Start new chapter
                current_chapter_segments = [segment]
                chapter_start = segment.start_time
            else:
                current_chapter_segments.append(segment)
        
        # Add final chapter
        if current_chapter_segments:
            chapter = self._create_chapter(current_chapter_segments, chapter_start)
            chapters.append(chapter)
        
        return chapters
    
    def _create_chapter(
        self, 
        segments: List[TopicSegment], 
        start_time: float
    ) -> ContentChapter:
        """Create a chapter from topic segments."""
        
        # Extract all keywords
        all_keywords = []
        for segment in segments:
            all_keywords.extend(segment.keywords)
        
        # Get most common keywords as key concepts
        keyword_counts = Counter(all_keywords)
        key_concepts = [word for word, count in keyword_counts.most_common(5)]
        
        # Generate chapter title
        if key_concepts:
            main_concept = key_concepts[0].title()
            title = f"Chapter: {main_concept}"
        else:
            title = f"Chapter {len(segments)} Topics"
        
        # Calculate average complexity
        complexities = [s.difficulty_level for s in segments]
        avg_complexity = np.mean(complexities) if complexities else 1.0
        
        # Generate chapter summary
        summaries = [s.summary for s in segments]
        chapter_summary = '. '.join(summaries[:3])  # First 3 summaries
        
        return ContentChapter(
            title=title,
            start_time=start_time,
            end_time=segments[-1].end_time,
            topics=segments,
            summary=chapter_summary,
            key_concepts=key_concepts,
            estimated_complexity=avg_complexity
        )
    
    def _analyze_difficulty_progression(
        self, 
        asr_words: List[ASRWord], 
        ocr_results: List[OCRResult]
    ) -> List[float]:
        """Analyze how difficulty changes over time."""
        
        progression = []
        window_size = 60.0  # 1 minute windows
        
        current_time = 0.0
        max_time = asr_words[-1].end if asr_words else 0.0
        
        while current_time < max_time:
            end_time = current_time + window_size
            
            # Get content in window
            window_words = [w for w in asr_words if current_time <= w.start <= end_time]
            window_ocr = [o for o in ocr_results if current_time <= o.timestamp <= end_time]
            
            if window_words:
                text = ' '.join([w.word for w in window_words])
                visual = ' '.join([o.text for o in window_ocr if o.text])
                
                difficulty = self._estimate_difficulty(text, visual)
                progression.append(difficulty)
            else:
                progression.append(1.0)  # Default difficulty
            
            current_time += window_size
        
        return progression
    
    def _extract_key_terms(self, transcript: str, visual_content: str) -> Dict[str, int]:
        """Extract key terms with frequency counts."""
        
        combined_text = transcript + ' ' + visual_content
        keywords = self._extract_keywords(combined_text)
        
        # Count occurrences in full text
        key_terms = {}
        for keyword in keywords:
            count = combined_text.lower().count(keyword.lower())
            key_terms[keyword] = count
        
        return key_terms
    
    def _recommend_review_points(
        self,
        topic_segments: List[TopicSegment],
        difficulty_progression: List[float],
        speed_segments: List[SpeedSegment]
    ) -> List[float]:
        """Recommend timestamps for review based on content analysis."""
        
        review_points = []
        
        # Add high-importance segments
        for segment in topic_segments:
            if segment.importance_score > 0.7:
                review_points.append(segment.start_time)
        
        # Add difficulty spikes
        for i, difficulty in enumerate(difficulty_progression[1:], 1):
            prev_difficulty = difficulty_progression[i-1]
            if difficulty > prev_difficulty + 1.0:  # Difficulty spike
                review_points.append(i * 60.0)  # Convert window index to time
        
        # Add transitions from normal to speed-up
        for segment in speed_segments:
            if segment.speed > 1.5 and segment.start > 0:
                review_points.append(segment.start)
        
        # Remove duplicates and sort
        review_points = sorted(list(set(review_points)))
        
        return review_points
    
    def _generate_executive_summary(
        self, 
        chapters: List[ContentChapter], 
        key_terms: Dict[str, int]
    ) -> str:
        """Generate an executive summary of the entire content."""
        
        if not chapters:
            return "No content analysis available."
        
        # Extract chapter titles
        chapter_titles = [chapter.title for chapter in chapters]
        
        # Get top key terms
        top_terms = sorted(key_terms.items(), key=lambda x: x[1], reverse=True)[:5]
        term_list = [term for term, count in top_terms]
        
        # Calculate overall complexity
        avg_complexity = np.mean([ch.estimated_complexity for ch in chapters])
        complexity_desc = ["basic", "introductory", "intermediate", "advanced", "expert"][min(4, int(avg_complexity)-1)]
        
        summary = f"This lecture covers {len(chapters)} main chapters focusing on {', '.join(term_list[:3])}. "
        summary += f"The content is at a {complexity_desc} level and includes: {', '.join(chapter_titles[:3])}."
        
        if len(chapters) > 3:
            summary += f" Additional topics include {len(chapters) - 3} more chapters."
        
        return summary




