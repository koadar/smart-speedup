"""
Advanced OCR system with handwriting recognition and mathematical equation detection.
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
import re
from dataclasses import dataclass

try:
    import torch
    import torchvision.transforms as transforms
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@dataclass
class AdvancedOCRResult:
    """Advanced OCR result with enhanced metadata."""
    text: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    content_type: str  # 'text', 'math', 'diagram', 'table'
    language: str
    handwritten: bool
    equation_latex: Optional[str] = None
    diagram_type: Optional[str] = None


class AdvancedOCREngine:
    """
    Advanced OCR engine that combines multiple recognition models:
    - Printed text recognition (EasyOCR)
    - Handwriting recognition (CRNN/LSTM)
    - Mathematical equation recognition (LaTeX generation)
    - Diagram/shape detection
    """
    
    def __init__(self):
        self.easyocr_reader = None
        self.handwriting_model = None
        self.math_model = None
        self.is_initialized = False
    
    def initialize(self, languages: List[str] = ['en']):
        """Initialize all OCR models."""
        try:
            # Initialize EasyOCR for printed text
            import easyocr
            self.easyocr_reader = easyocr.Reader(languages, gpu=TORCH_AVAILABLE)
            
            # TODO: Initialize handwriting recognition model
            # self.handwriting_model = self._load_handwriting_model()
            
            # TODO: Initialize math equation recognition
            # self.math_model = self._load_math_model()
            
            self.is_initialized = True
            
        except Exception as e:
            print(f"Warning: Could not initialize advanced OCR: {e}")
            self.is_initialized = False
    
    def process_frame(
        self, 
        frame: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None
    ) -> List[AdvancedOCRResult]:
        """
        Process a video frame with advanced OCR capabilities.
        
        Args:
            frame: Input video frame
            roi: Optional region of interest (x1, y1, x2, y2)
        
        Returns:
            List of advanced OCR results
        """
        if not self.is_initialized:
            return []
        
        # Apply ROI if specified
        if roi:
            x1, y1, x2, y2 = roi
            frame = frame[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1
        else:
            offset_x, offset_y = 0, 0
        
        results = []
        
        # 1. Detect content regions
        content_regions = self._detect_content_regions(frame)
        
        for region in content_regions:
            # Extract region
            x1, y1, x2, y2 = region['bbox']
            region_img = frame[y1:y2, x1:x2]
            
            # Classify content type
            content_type = self._classify_content_type(region_img)
            
            # Process based on content type
            if content_type == 'math':
                result = self._process_math_region(region_img, region['bbox'], offset_x, offset_y)
            elif content_type == 'handwritten':
                result = self._process_handwriting_region(region_img, region['bbox'], offset_x, offset_y)
            elif content_type == 'diagram':
                result = self._process_diagram_region(region_img, region['bbox'], offset_x, offset_y)
            else:
                result = self._process_text_region(region_img, region['bbox'], offset_x, offset_y)
            
            if result:
                results.append(result)
        
        return results
    
    def _detect_content_regions(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect different content regions in the frame.
        Uses contour detection and morphological operations.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Adaptive threshold for text detection
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Morphological operations to connect text
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100:  # Filter small noise
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter based on aspect ratio and size
            aspect_ratio = w / h
            if aspect_ratio > 10 or aspect_ratio < 0.1:  # Skip very thin regions
                continue
            
            regions.append({
                'bbox': (x, y, x + w, y + h),
                'area': area,
                'aspect_ratio': aspect_ratio
            })
        
        # Sort by area (largest first)
        regions.sort(key=lambda x: x['area'], reverse=True)
        
        return regions[:10]  # Top 10 regions
    
    def _classify_content_type(self, region_img: np.ndarray) -> str:
        """
        Classify the type of content in a region.
        """
        gray = cv2.cvtColor(region_img, cv2.COLOR_BGR2GRAY)
        
        # Check for mathematical symbols
        if self._has_math_symbols(gray):
            return 'math'
        
        # Check for handwriting characteristics
        if self._is_handwritten(gray):
            return 'handwritten'
        
        # Check for diagrams/shapes
        if self._has_geometric_shapes(gray):
            return 'diagram'
        
        return 'text'
    
    def _has_math_symbols(self, gray_img: np.ndarray) -> bool:
        """Detect mathematical symbols using template matching."""
        # Common math symbols to detect: +, -, ×, ÷, =, ∫, ∑, etc.
        # This is a simplified version - in production, use trained classifiers
        
        # Look for specific patterns
        binary = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        
        # Check for horizontal lines (equals, minus)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
        
        # Check for specific aspect ratios common in math
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        math_indicators = 0
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h
            
            # Check for square-like shapes (common in math)
            if 0.8 <= aspect_ratio <= 1.2 and w > 10 and h > 10:
                math_indicators += 1
        
        return math_indicators > 2 or cv2.countNonZero(horizontal_lines) > 50
    
    def _is_handwritten(self, gray_img: np.ndarray) -> bool:
        """
        Detect handwriting characteristics.
        Handwritten text typically has:
        - More irregular edges
        - Variable stroke width
        - Less uniform spacing
        """
        # Calculate edge variance
        edges = cv2.Canny(gray_img, 50, 150)
        
        # Calculate stroke width variation
        binary = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        
        # Distance transform to analyze stroke width
        dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
        
        # Handwritten text has higher stroke width variation
        stroke_variance = np.var(dist_transform[dist_transform > 0])
        
        # Edge density (handwritten text has more irregular edges)
        edge_density = np.sum(edges > 0) / (gray_img.shape[0] * gray_img.shape[1])
        
        return stroke_variance > 1.5 and edge_density > 0.05
    
    def _has_geometric_shapes(self, gray_img: np.ndarray) -> bool:
        """Detect geometric shapes and diagrams."""
        edges = cv2.Canny(gray_img, 50, 150)
        
        # Detect lines using Hough transform
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, 
                               minLineLength=20, maxLineGap=10)
        
        # Detect circles
        circles = cv2.HoughCircles(gray_img, cv2.HOUGH_GRADIENT, 1, 20,
                                  param1=50, param2=30, minRadius=10, maxRadius=100)
        
        # Detect contours that could be shapes
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        shape_indicators = 0
        if lines is not None and len(lines) > 3:
            shape_indicators += 1
        if circles is not None and len(circles[0]) > 0:
            shape_indicators += 1
        
        # Check for polygonal shapes
        for contour in contours:
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            if len(approx) >= 3 and len(approx) <= 8:  # Triangle to octagon
                shape_indicators += 1
        
        return shape_indicators > 2
    
    def _process_text_region(
        self, 
        region_img: np.ndarray, 
        bbox: Tuple[int, int, int, int],
        offset_x: int, 
        offset_y: int
    ) -> Optional[AdvancedOCRResult]:
        """Process a standard text region."""
        if not self.easyocr_reader:
            return None
        
        try:
            results = self.easyocr_reader.readtext(region_img)
            if not results:
                return None
            
            # Combine all text in the region
            combined_text = ' '.join([result[1] for result in results])
            avg_confidence = np.mean([result[2] for result in results])
            
            x1, y1, x2, y2 = bbox
            adjusted_bbox = (x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y)
            
            return AdvancedOCRResult(
                text=combined_text,
                confidence=avg_confidence,
                bbox=adjusted_bbox,
                content_type='text',
                language='en',  # TODO: Auto-detect language
                handwritten=False
            )
            
        except Exception:
            return None
    
    def _process_handwriting_region(
        self, 
        region_img: np.ndarray, 
        bbox: Tuple[int, int, int, int],
        offset_x: int, 
        offset_y: int
    ) -> Optional[AdvancedOCRResult]:
        """Process a handwritten region."""
        # TODO: Implement CRNN/LSTM handwriting recognition
        # For now, fall back to EasyOCR
        return self._process_text_region(region_img, bbox, offset_x, offset_y)
    
    def _process_math_region(
        self, 
        region_img: np.ndarray, 
        bbox: Tuple[int, int, int, int],
        offset_x: int, 
        offset_y: int
    ) -> Optional[AdvancedOCRResult]:
        """Process a mathematical equation region."""
        # Use EasyOCR for basic text extraction
        text_result = self._process_text_region(region_img, bbox, offset_x, offset_y)
        
        if text_result:
            # TODO: Convert to LaTeX using trained model
            latex_equation = self._convert_to_latex(text_result.text)
            
            return AdvancedOCRResult(
                text=text_result.text,
                confidence=text_result.confidence,
                bbox=text_result.bbox,
                content_type='math',
                language=text_result.language,
                handwritten=False,
                equation_latex=latex_equation
            )
        
        return None
    
    def _process_diagram_region(
        self, 
        region_img: np.ndarray, 
        bbox: Tuple[int, int, int, int],
        offset_x: int, 
        offset_y: int
    ) -> Optional[AdvancedOCRResult]:
        """Process a diagram/shape region."""
        diagram_type = self._classify_diagram_type(region_img)
        
        x1, y1, x2, y2 = bbox
        adjusted_bbox = (x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y)
        
        return AdvancedOCRResult(
            text=f"[{diagram_type}]",
            confidence=0.8,  # Diagram detection confidence
            bbox=adjusted_bbox,
            content_type='diagram',
            language='visual',
            handwritten=False,
            diagram_type=diagram_type
        )
    
    def _classify_diagram_type(self, region_img: np.ndarray) -> str:
        """Classify the type of diagram."""
        gray = cv2.cvtColor(region_img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Detect specific shapes
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        shapes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100:
                continue
            
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            if len(approx) == 3:
                shapes.append('triangle')
            elif len(approx) == 4:
                shapes.append('rectangle')
            elif len(approx) > 8:
                shapes.append('circle')
        
        # Detect lines
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30)
        
        if len(shapes) > 3:
            return 'geometric_diagram'
        elif lines is not None and len(lines) > 5:
            return 'graph_or_chart'
        elif 'circle' in shapes:
            return 'circular_diagram'
        else:
            return 'unknown_diagram'
    
    def _convert_to_latex(self, text: str) -> str:
        """
        Convert mathematical text to LaTeX format.
        This is a simplified version - in production, use a trained model.
        """
        # Basic conversions
        latex = text
        
        # Common substitutions
        substitutions = {
            'integral': r'\int',
            'sum': r'\sum',
            'sqrt': r'\sqrt',
            'alpha': r'\alpha',
            'beta': r'\beta',
            'gamma': r'\gamma',
            'delta': r'\delta',
            'pi': r'\pi',
            'infinity': r'\infty',
            '+-': r'\pm',
            '>=': r'\geq',
            '<=': r'\leq',
            '!=': r'\neq',
            '*': r'\cdot',
            '^': '^',
            '/': r'\frac'
        }
        
        for text_pattern, latex_pattern in substitutions.items():
            latex = latex.replace(text_pattern, latex_pattern)
        
        return latex


# Global instance
_advanced_ocr_engine: Optional[AdvancedOCREngine] = None


def get_advanced_ocr_engine() -> AdvancedOCREngine:
    """Get or create global advanced OCR engine."""
    global _advanced_ocr_engine
    if _advanced_ocr_engine is None:
        _advanced_ocr_engine = AdvancedOCREngine()
    return _advanced_ocr_engine


def process_frame_advanced_ocr(
    frame: np.ndarray,
    languages: List[str] = ['en'],
    roi: Optional[Tuple[int, int, int, int]] = None
) -> List[AdvancedOCRResult]:
    """
    Convenience function for advanced OCR processing.
    """
    engine = get_advanced_ocr_engine()
    
    if not engine.is_initialized:
        engine.initialize(languages)
    
    return engine.process_frame(frame, roi)




