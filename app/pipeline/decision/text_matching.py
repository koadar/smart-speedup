"""
Advanced text matching and normalization for OCR-ASR comparison.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional

from rapidfuzz import fuzz


# Character mappings for OCR error correction
OCR_CHAR_MAP = {
    "0": "o", "1": "l", "2": "z", "3": "e", "4": "a", "5": "s",
    "6": "g", "7": "t", "8": "b", "9": "g", "@": "a", "$": "s",
    "|": "l", "!": "i", "€": "e", "¢": "c", "£": "e", "¥": "y",
    "§": "s", "©": "c", "®": "r", "°": "o", "²": "2", "³": "3",
    "µ": "u", "¶": "p", "¹": "1", "º": "o", "¼": "1", "½": "1", "¾": "3"
}

# Common math/CS token normalizations
MATH_TOKEN_MAP = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon",
    "ζ": "zeta", "η": "eta", "θ": "theta", "ι": "iota", "κ": "kappa",
    "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "π": "pi",
    "ρ": "rho", "σ": "sigma", "τ": "tau", "υ": "upsilon", "φ": "phi",
    "χ": "chi", "ψ": "psi", "ω": "omega",
    "∑": "sum", "∏": "product", "∫": "integral", "∂": "partial",
    "∇": "nabla", "√": "sqrt", "∞": "infinity", "≤": "leq", "≥": "geq",
    "≠": "neq", "≈": "approx", "∈": "in", "∉": "notin", "⊂": "subset",
    "⊃": "superset", "∪": "union", "∩": "intersection", "∅": "emptyset",
    "→": "arrow", "←": "leftarrow", "↑": "uparrow", "↓": "downarrow",
    "⇒": "implies", "⇔": "iff", "∀": "forall", "∃": "exists",
    "++": "increment", "--": "decrement", "!=": "notequal", "==": "equal",
    "<=": "leq", ">=": "geq", "&&": "and", "||": "or", "!": "not"
}


def normalize_text_advanced(text: str, use_stemming: bool = False) -> str:
    """
    Advanced text normalization for better OCR-ASR matching.
    
    Steps:
    1. Unicode normalization
    2. Case normalization
    3. OCR error correction
    4. Math/CS token normalization
    5. Remove punctuation (keep spaces and colons)
    6. Collapse repeated characters
    7. Optional stemming
    8. Whitespace normalization
    """
    if not text:
        return ""
    
    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)
    
    # Case normalization
    text = text.lower()
    
    # OCR error correction
    for ocr_char, replacement in OCR_CHAR_MAP.items():
        text = text.replace(ocr_char, replacement)
    
    # Math/CS token normalization
    for symbol, word in MATH_TOKEN_MAP.items():
        text = text.replace(symbol, f" {word} ")
    
    # Number normalization (convert spelled-out numbers)
    text = _normalize_numbers(text)
    
    # Remove punctuation except spaces and colons
    text = re.sub(r"[^a-z0-9\s:]", " ", text)
    
    # Collapse repeated characters (but preserve double letters that are common)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    
    # Handle common word variations
    text = _normalize_common_words(text)
    
    # Optional stemming
    if use_stemming:
        text = _apply_stemming(text)
    
    # Whitespace normalization
    text = re.sub(r"\s+", " ", text).strip()
    
    return text


def _normalize_numbers(text: str) -> str:
    """Normalize spelled-out numbers to digits."""
    number_words = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
        "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
        "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
        "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
        "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
        "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "1000"
    }
    
    for word, digit in number_words.items():
        text = re.sub(rf"\b{word}\b", digit, text)
    
    return text


def _normalize_common_words(text: str) -> str:
    """Normalize common word variations."""
    # Common abbreviations and variations
    replacements = {
        r"\bthru\b": "through",
        r"\bw/\b": "with",
        r"\bw/o\b": "without",
        r"\bu\b": "you",
        r"\br\b": "are",
        r"\bur\b": "your",
        r"\bn\b": "and",
        r"\b&\b": "and",
        r"\bplus\b": "+",
        r"\bminus\b": "-",
        r"\btimes\b": "*",
        r"\bdivided by\b": "/",
        r"\bequals\b": "=",
        r"\bis equal to\b": "=",
        r"\bgreater than\b": ">",
        r"\bless than\b": "<",
        r"\bpercent\b": "%",
        r"\bdegrees\b": "degrees",
        r"\bcelsius\b": "c",
        r"\bfahrenheit\b": "f"
    }
    
    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    
    return text


def _apply_stemming(text: str) -> str:
    """Apply simple stemming rules."""
    try:
        from nltk.stem import PorterStemmer
        stemmer = PorterStemmer()
        words = text.split()
        stemmed_words = [stemmer.stem(word) for word in words]
        return " ".join(stemmed_words)
    except ImportError:
        # Fallback: simple suffix removal
        words = text.split()
        stemmed_words = []
        
        for word in words:
            # Simple stemming rules
            if len(word) > 4:
                if word.endswith("ing"):
                    word = word[:-3]
                elif word.endswith("ed"):
                    word = word[:-2]
                elif word.endswith("er"):
                    word = word[:-2]
                elif word.endswith("est"):
                    word = word[:-3]
                elif word.endswith("ly"):
                    word = word[:-2]
                elif word.endswith("tion"):
                    word = word[:-4]
                elif word.endswith("ness"):
                    word = word[:-4]
            
            stemmed_words.append(word)
        
        return " ".join(stemmed_words)


def compute_text_similarity(
    ocr_text: str,
    asr_text: str,
    use_stemming: bool = False,
    token_set_weight: float = 0.7,
    partial_weight: float = 0.3
) -> Dict[str, float]:
    """
    Compute comprehensive text similarity between OCR and ASR.
    
    Returns dict with:
    - token_set_ratio: Token set ratio (good for reordered text)
    - partial_ratio: Partial ratio (good for substring matches)
    - weighted_score: Weighted combination
    - length_ratio: Length similarity ratio
    """
    # Normalize both texts
    ocr_norm = normalize_text_advanced(ocr_text, use_stemming)
    asr_norm = normalize_text_advanced(asr_text, use_stemming)
    
    if not ocr_norm or not asr_norm:
        return {
            "token_set_ratio": 0.0,
            "partial_ratio": 0.0,
            "weighted_score": 0.0,
            "length_ratio": 0.0
        }
    
    # Compute different similarity metrics
    token_set_ratio = fuzz.token_set_ratio(ocr_norm, asr_norm)
    partial_ratio = fuzz.partial_ratio(ocr_norm, asr_norm)
    
    # Weighted combination
    weighted_score = (
        token_set_weight * token_set_ratio +
        partial_weight * partial_ratio
    )
    
    # Length similarity (penalize very different lengths)
    len_ocr = len(ocr_norm.split())
    len_asr = len(asr_norm.split())
    if len_ocr == 0 and len_asr == 0:
        length_ratio = 100.0
    elif len_ocr == 0 or len_asr == 0:
        length_ratio = 0.0
    else:
        length_ratio = min(len_ocr, len_asr) / max(len_ocr, len_asr) * 100.0
    
    return {
        "token_set_ratio": float(token_set_ratio),
        "partial_ratio": float(partial_ratio),
        "weighted_score": float(weighted_score),
        "length_ratio": float(length_ratio)
    }


def compute_repetition_score(text: str, window_size: int = 5) -> float:
    """
    Compute repetition score within text using sliding n-gram windows.
    Returns percentage of repeated n-grams.
    """
    if not text:
        return 0.0
    
    words = text.split()
    if len(words) < window_size * 2:
        return 0.0
    
    # Generate n-grams
    ngrams = []
    for i in range(len(words) - window_size + 1):
        ngram = " ".join(words[i:i + window_size])
        ngrams.append(ngram)
    
    if not ngrams:
        return 0.0
    
    # Count unique vs total
    unique_ngrams = set(ngrams)
    total_ngrams = len(ngrams)
    repeated_count = total_ngrams - len(unique_ngrams)
    
    return (repeated_count / total_ngrams) * 100.0 if total_ngrams > 0 else 0.0

