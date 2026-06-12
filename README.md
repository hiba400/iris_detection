# Iris Recognition System

A complete biometric iris detection and recognition system with a modern futuristic frontend and Python OpenCV backend.

## Features

### Frontend
- Modern dark futuristic UI with neon blue/cyan colors
- Glassmorphism design with smooth animations
- Real-time webcam integration
- Interactive scanning interface
- Responsive design for all devices
- ACCESS GRANTED/DENIED result display with confidence percentage

### Backend (Python + OpenCV)
- Real-time face detection using Haar cascades
- Eye detection with glasses support
- Iris localization using Hough circle transform
- Image preprocessing (grayscale, histogram equalization, noise reduction, edge detection)
- Modular architecture for easy maintenance
- REST API for frontend integration

## Architecture

### Frontend Files
- `index.html` - Main HTML structure
- `styles.css` - Futuristic styling with animations
- `script.js` - Interactive JavaScript with webcam access

### Backend Files
- `main.py` - Main system coordination and real-time webcam processing
- `config.py` - System parameters and configuration
- `preprocessing.py` - Image preprocessing pipeline
- `detection.py` - Face, eye, and iris detection
- `drawing.py` - Visualization of detection results
- `utils.py` - Utility functions
- `api_server.py` - Flask REST API server

## Installation

### Prerequisites
- Python 3.8 or higher
- Webcam
- Modern web browser

### Backend Setup

1. Create a virtual environment:
```bash
python -m venv venv
```

2. Activate the virtual environment:
```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Standalone Backend (OpenCV Window)

Run the main Python script for real-time detection with OpenCV window:

```bash
python main.py
```

**Controls:**
- `q` - Quit
- `s` - Start scan
- `r` - Reset detection
- `f` - Save frame

### Option 2: Web Interface with Backend API

1. Start the Flask API server:
```bash
python api_server.py
```

2. Open `index.html` in a web browser

3. Click "Start Iris Detection" to begin scanning

The frontend will:
- Access your webcam
- Capture frames
- Send them to the Python backend
- Display detection results

## System Components

### Preprocessing Pipeline
1. Grayscale conversion
2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
3. Bilateral filtering for noise reduction
4. Gaussian blur for smoothing
5. Image sharpening

### Detection Pipeline
1. Face detection using Haar cascades
2. Eye detection within face region
3. Iris localization using Hough circle transform
4. Pupil detection for refinement

### Configuration

Edit `config.py` to customize:
- Camera settings
- Detection parameters
- Display options
- Performance settings

## API Endpoints

### POST /api/detect
Detect iris from uploaded image.

**Request:**
```json
{
  "image": "base64_encoded_image"
}
```

**Response:**
```json
{
  "status": "granted|denied",
  "confidence": 95.5,
  "iris_count": 2,
  "eyes_detected": 2,
  "face_detected": true,
  "detection_results": {
    "face": [x, y, w, h],
    "eyes": [[x, y, w, h], ...],
    "iris": [[x, y, r], ...]
  }
}
```

### GET /api/health
Health check endpoint.

### GET /api/config
Get system configuration.

## Technologies Used

- **Python** - Core programming language
- **OpenCV** - Computer vision and image processing
- **NumPy** - Numerical computing
- **Flask** - REST API server
- **HTML/CSS/JavaScript** - Frontend interface

## Project Structure

```
iris-detection-project/
├── index.html              # Frontend HTML
├── styles.css              # Frontend styling
├── script.js               # Frontend JavaScript
├── main.py                 # Main backend script
├── config.py               # Configuration
├── preprocessing.py        # Image preprocessing
├── detection.py            # Detection algorithms
├── drawing.py              # Visualization
├── utils.py                # Utilities
├── api_server.py           # Flask API server
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Notes

- The system uses Haar cascades built into OpenCV for face and eye detection
- Iris detection uses Hough circle transform for circular pattern recognition
- The frontend falls back to simulation mode if the Python backend is unavailable
- For production use, consider implementing a proper iris recognition database

## License

This project is for educational and demonstration purposes.
