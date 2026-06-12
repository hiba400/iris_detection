"""
Configuration file for Iris Recognition System
Contains all system parameters and settings
"""

import os
import cv2

# Camera Settings
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
CAMERA_INDEX = 0  # Default webcam index

# Detection Parameters - Use OpenCV's built-in Haar cascades
FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
EYE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_eye.xml'
EYEGLASSES_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml'

# If Haar cascades are not available locally, use OpenCV's built-in
USE_BUILTIN_CASCADES = False

# Iris Detection Parameters
MIN_IRIS_RADIUS = 20
MAX_IRIS_RADIUS = 80
IRIS_CIRCLE_THRESHOLD = 30  # For Hough circle detection
CANNY_THRESHOLD_1 = 50
CANNY_THRESHOLD_2 = 150
HOUGH_CIRCLE_DP = 1.2
HOUGH_CIRCLE_MIN_DIST = 100

# Preprocessing Parameters
GAUSSIAN_KERNEL_SIZE = (5, 5)
GAUSSIAN_SIGMA = 0
MEDIAN_BLUR_KERNEL = 3
BILATERAL_FILTER_D = 9
BILATERAL_FILTER_SIGMA_COLOR = 75
BILATERAL_FILTER_SIGMA_SPACE = 75

# Recognition Parameters
CONFIDENCE_THRESHOLD = 0.85
MATCH_THRESHOLD = 0.7

# Display Parameters
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
SHOW_FPS = True
SHOW_DEBUG_INFO = True
SAVE_RESULTS = False
OUTPUT_DIR = 'results'

# Colors (BGR format for OpenCV)
COLOR_FACE = (255, 0, 0)        # Blue
COLOR_EYE = (0, 255, 0)         # Green
COLOR_IRIS = (0, 0, 255)        # Red
COLOR_PUPIL = (255, 255, 0)     # Cyan
COLOR_TEXT = (255, 255, 255)    # White
COLOR_SUCCESS = (0, 255, 0)      # Green
COLOR_FAILURE = (0, 0, 255)     # Red

# Line thickness
LINE_THICKNESS = 2
CIRCLE_THICKNESS = 2

# Font settings
FONT_FACE = 0  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.7
FONT_THICKNESS = 2

# Processing Settings
ENABLE_FACE_DETECTION = True
ENABLE_EYE_DETECTION = True
ENABLE_IRIS_DETECTION = True
ENABLE_RECOGNITION = False  # Set to True when implementing recognition

# Performance Settings
SKIP_FRAMES = 0  # Number of frames to skip for performance
PROCESSING_SCALE = 1.0  # Scale factor for processing (0.5 = half resolution)

# File Paths
DATABASE_PATH = 'iris_database.json'
LOG_FILE = 'iris_system.log'

# Create output directory if it doesn't exist
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
