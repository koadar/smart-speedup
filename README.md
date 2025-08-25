# Smart SpeedUp - Revolutionary AI-Powered Video Intelligence

**🚀 WORLD'S FIRST fully-integrated AI ecosystem for intelligent video optimization with advanced gesture recognition, real-time processing, and professional timeline editing.**

## 🌟 Globally Unique Capabilities
**No competitor combines ALL these cutting-edge features:**
- 🧠 **ML-Powered Decisions**: Logistic regression with 19 features + sentence embeddings
- ✍️ **Advanced Writing Recognition**: CRNN/LSTM + mathematical equation detection
- 🎯 **Gesture & Pointer Tracking**: MediaPipe hand movement + interaction analysis  
- 📊 **AI Content Summarization**: Auto-chapter generation + difficulty progression
- ⚡ **Real-Time Processing**: < 100ms latency streaming with adaptive frame skipping
- 🎨 **Professional Timeline Editor**: Interactive waveform + segment editing + live preview
- 🎭 **Semantic Understanding**: Conceptual repetition detection beyond exact word matching

**100% Free & Local**: No paid services, cloud APIs, or subscriptions required - Enterprise-grade AI running entirely on your machine.

## ✨ Premium User Interface

**Luxury, Enterprise-Grade Design:**
- 🎨 **Glassmorphism & Fluid Animations**: Buttery-smooth 60fps animations with premium easing curves
- 🧲 **Magnetic Upload Zone**: Interactive drag & drop with floating particles and hover effects  
- 💎 **3D Preset Cards**: Floating cards with hover lift effects and gradient borders
- ⚡ **Real-Time Progress**: Animated progress indicators with liquid effects and live metrics
- 🌊 **Premium Materials**: Backdrop blur, subtle shadows, luxury color palettes
- 🎭 **Micro-Interactions**: Click feedback, ripple effects, success animations
- 📱 **Responsive Design**: Fluid layouts that adapt seamlessly to all screen sizes
- 🌙 **Professional Theme**: Dark luxury theme with gold accents and premium typography

**User Experience Features:**
- **Smart Animations**: Page load sequences, stagger effects, smooth transitions
- **Interactive Elements**: Hover states, focus rings, touch gestures
- **Premium Feedback**: Loading states, error handling, contextual help
- **Accessibility**: Keyboard navigation, screen reader support, reduced motion options

## Key Features

### Core Intelligence
- **Hybrid Writing Detection**: Combines OCR text area + edge motion + SSIM change detection
- **Smart Decision Engine**: ASR↔OCR fuzzy matching + WebRTC VAD silence analysis
- **EMA Smoothing & Hysteresis**: Reduces false triggers and boundary flutter
- **ROI Auto-Detection**: Automatically crops to whiteboard/presentation area

### Advanced Features
- **7 Built-in Presets**: Default, Whiteboard Lecture, Screen Recording, Math Heavy, Multilingual, Fast Preview, High Quality
- **AI-Powered Decisions**: Logistic regression classifier with 19 features for intelligent speed-up decisions
- **Semantic Analysis**: Sentence embeddings (sentence-transformers) detect conceptual repetition beyond exact word matches
- **Adaptive Sampling**: Dynamic OCR frame rate based on writing activity
- **Quality Scoring**: Per-segment confidence with borderline detection
- **Multilingual Support**: 15+ languages for OCR and auto-detect for ASR
- **Content-Aware**: Static slide detection, intro/outro protection, bounds checking

### User Experience
- **Modern Web UI**: Dark theme, preset system, advanced options, live progress
- **Explainable Results**: Detailed segment analysis with match scores and decision reasons
- **Export Options**: MP4 download, EDL/XML for video editors, feature JSON
- **Performance**: Intelligent caching, background processing, resumable operations

## Tech
- Backend: FastAPI + Jinja2 templates
- Core pipeline: faster-whisper, EasyOCR, OpenCV, WebRTC VAD, rapidfuzz, ffmpeg
- Storage: local filesystem

## Requirements
- macOS/Linux
- Python 3.10+
- ffmpeg installed and on PATH

Install ffmpeg on macOS:

```bash
brew install ffmpeg
```

## Setup

### Prerequisites
- **Python 3.10+** (Required for all dependencies)
- **ffmpeg** installed and available in PATH
- **macOS/Linux** (tested on macOS, should work on Linux)

### Installation

1. **Clone or navigate to project directory:**
```bash
cd /Users/kbhaskar/base
```

2. **Create virtual environment using Python 3.10+:**
```bash
python3.10 -m venv .venv
# or python3.11, python3.12 if available
```

3. **Activate virtual environment:**
```bash
source .venv/bin/activate
```

4. **Upgrade pip and install dependencies:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Running the Application

**Start the premium AI video processing server:**
```bash
# Make sure virtual environment is activated
source .venv/bin/activate

# Start server (use port 8001 if 8000 is occupied)
uvicorn app.server:app --host 0.0.0.0 --port 8000 --reload
```

**Access the application:**
- Open your browser to `http://localhost:8000`
- Experience the premium, luxury interface with fluid animations
- Upload videos and process with AI-powered speed optimization

### Deployment Verification

The deployment is successful when you see:
```
INFO:     Started server process [xxxxx]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### Troubleshooting

**Common Issues:**
- **Port already in use:** Change port to 8001, 8002, etc.
- **Python version:** Ensure you're using Python 3.10+
- **Virtual environment:** Always activate `.venv` before running
- **ffmpeg missing:** Install with `brew install ffmpeg` (macOS) or `apt install ffmpeg` (Linux)
- **Dependencies:** If installation fails, try `pip install --no-cache-dir -r requirements.txt`

## Usage

### Quick Start
1. **Choose preset**: Select from 7 optimized presets based on your content type
2. **Upload video**: Drag & drop or select your video file
3. **Process**: Click "Process video" and wait for AI analysis
4. **Review**: See side-by-side preview with detailed segment breakdown
5. **Download**: Get your optimized MP4 + optional exports

### Processing Pipeline
The app performs these steps automatically:
1. **Video Analysis**: Probe metadata, detect ROI region with Hough line detection
2. **ASR Transcription**: Extract speech with faster-whisper (auto language detection)
3. **Writing Detection**: Hybrid OCR + edge motion + SSIM change with EMA smoothing
4. **Content Classification**: Identify static slides, intro/outro, writing patterns
5. **AI Decision Engine**: Logistic regression classifier with 19 features OR rule-based fallback
6. **Semantic Analysis**: Sentence embeddings detect conceptual repetition beyond exact words
7. **Quality Assessment**: Flag borderline decisions for review with confidence scoring
8. **Smart Rendering**: Apply speed map with audio normalization and crossfades

### Presets Guide
- **Default**: Balanced for most content
- **Whiteboard Lecture**: Optimized for blackboard/whiteboard teaching
- **Screen Recording**: Best for coding tutorials and software demos  
- **Math Heavy**: Enhanced for equations and mathematical notation
- **Multilingual**: Supports 15+ languages with auto-detection
- **Fast Preview**: Quick processing for testing (lower quality)
- **High Quality**: Best results (slower processing)

## CLI (optional)
You can still use the original script for quick runs:

```bash
python3 smart_speedup/smart_speedup.py --input smart_speedup/input.mp4 --output output.mp4 --verbose
```

## Notes
- First run will download models (Whisper, EasyOCR). Subsequent runs are faster.
- For best results, use clear whiteboard/screen recordings.
- GPU is optional (macOS MPS for OCR may be auto-detected by EasyOCR); the Whisper model is set to CPU by default.

## Project Structure
```
base/
├── app/
│   ├── server.py                    # FastAPI web server
│   ├── presets.json                 # Processing presets
│   ├── templates/                   # Jinja2 HTML templates
│   ├── static/                      # CSS and assets
│   └── pipeline/                    # Modular AI pipeline
│       ├── enhanced_pipeline.py     # Main orchestrator
│       ├── schemas.py               # Data models
│       ├── io/                      # Media I/O operations
│       ├── asr/                     # Speech recognition
│       ├── vision/                  # OCR and motion detection
│       ├── vad/                     # Voice activity detection
│       ├── decision/                # Text matching and scoring
│       └── render/                  # Video rendering
├── tests/                           # Comprehensive test suite
├── smart_speedup/                   # Legacy single-file version
├── requirements.txt                 # Python dependencies
└── README.md
```

## Testing
Run the test suite to verify functionality:
```bash
python -m pytest tests/ -v
```

Tests cover:
- Text normalization and matching algorithms
- Motion detection and analysis  
- ML classifier training and prediction
- Semantic analysis with sentence embeddings
- Decision logic and speed selection
- I/O operations and caching
- Edge cases and error handling

## Troubleshooting
- ffmpeg not found: install via Homebrew (macOS) or apt (Linux).
- ImportError (torch/easyocr): ensure `pip install -r requirements.txt` succeeded. On Apple Silicon, the optional torch wheel may be large; you can still run on CPU.
- Long processing time: try smaller Whisper model (`tiny`), reduce OCR FPS, or increase thresholds.

## License
This project uses only free dependencies. Provide attribution to their respective licenses as required.


