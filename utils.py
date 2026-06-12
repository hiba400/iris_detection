"""
Utility functions for Iris Recognition System
Contains helper functions for logging, timing, and common operations
"""

import cv2
import numpy as np
import time
import json
import os
from datetime import datetime
import logging

def setup_logging(log_file='iris_system.log'):
    """
    Setup logging configuration
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def calculate_fps(frame_count, start_time):
    """
    Calculate frames per second
    """
    elapsed_time = time.time() - start_time
    if elapsed_time > 0:
        fps = frame_count / elapsed_time
        return fps
    return 0

def resize_image(image, width=None, height=None, maintain_aspect=True):
    """
    Resize image while optionally maintaining aspect ratio
    """
    if width is None and height is None:
        return image
    
    h, w = image.shape[:2]
    
    if maintain_aspect:
        if width is None:
            ratio = height / h
            new_dim = (int(w * ratio), height)
        elif height is None:
            ratio = width / w
            new_dim = (width, int(h * ratio))
        else:
            ratio = min(width / w, height / h)
            new_dim = (int(w * ratio), int(h * ratio))
    else:
        new_dim = (width if width else w, height if height else h)
    
    return cv2.resize(image, new_dim, interpolation=cv2.INTER_AREA)

def crop_eye_region(image, eye_coords, padding=20):
    """
    Crop the eye region from the image with padding
    """
    x, y, w, h = eye_coords
    
    # Add padding
    x_start = max(0, x - padding)
    y_start = max(0, y - padding)
    x_end = min(image.shape[1], x + w + padding)
    y_end = min(image.shape[0], y + h + padding)
    
    return image[y_start:y_end, x_start:x_end]

def validate_circle(circle, min_radius, max_radius, image_shape):
    """
    Validate if a detected circle is within acceptable parameters
    """
    if circle is None:
        return False
    
    x, y, r = circle
    
    # Check radius bounds
    if r < min_radius or r > max_radius:
        return False
    
    # Check if circle is within image bounds
    if x - r < 0 or x + r > image_shape[1]:
        return False
    if y - r < 0 or y + r > image_shape[0]:
        return False
    
    return True

def get_circularity(contour):
    """
    Calculate circularity of a contour
    """
    if contour is None or len(contour) == 0:
        return 0
    
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    
    if perimeter == 0:
        return 0
    
    circularity = 4 * np.pi * area / (perimeter ** 2)
    return circularity

def load_cascade_classifier(cascade_path, use_builtin=True):
    """
    Load Haar cascade classifier, fallback to built-in if local file not found
    """
    if use_builtin:
        try:
            return cv2.CascadeClassifier(cv2.data.haarcascades + cascade_path)
        except:
            pass
    
    # Try loading from local path
    if os.path.exists(cascade_path):
        return cv2.CascadeClassifier(cascade_path)
    
    # Try loading without path (if it's in current directory)
    try:
        return cv2.CascadeClassifier(cascade_path)
    except:
        return None

def save_result(image, output_dir, filename=None):
    """
    Save result image to directory
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"result_{timestamp}.jpg"
    
    output_path = os.path.join(output_dir, filename)
    cv2.imwrite(output_path, image)
    return output_path

def load_database(database_path):
    """
    Load iris database from JSON file
    """
    if os.path.exists(database_path):
        with open(database_path, 'r') as f:
            return json.load(f)
    return {}

def save_database(database, database_path):
    """
    Save iris database to JSON file
    """
    with open(database_path, 'w') as f:
        json.dump(database, f, indent=4)

def calculate_distance(point1, point2):
    """
    Calculate Euclidean distance between two points
    """
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def normalize_image(image):
    """
    Normalize image to range [0, 1]
    """
    return image.astype(np.float32) / 255.0

def denormalize_image(image):
    """
    Denormalize image to range [0, 255]
    """
    return (image * 255).astype(np.uint8)

def apply_gamma_correction(image, gamma=1.0):
    """
    Apply gamma correction to image
    """
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(image, table)

def get_image_stats(image):
    """
    Get basic statistics of an image
    """
    if len(image.shape) == 3:
        # Color image
        stats = {
            'mean': np.mean(image, axis=(0, 1)).tolist(),
            'std': np.std(image, axis=(0, 1)).tolist(),
            'min': np.min(image, axis=(0, 1)).tolist(),
            'max': np.max(image, axis=(0, 1)).tolist()
        }
    else:
        # Grayscale image
        stats = {
            'mean': float(np.mean(image)),
            'std': float(np.std(image)),
            'min': float(np.min(image)),
            'max': float(np.max(image))
        }
    
    return stats

def create_directory_if_not_exists(directory):
    """
    Create directory if it doesn't exist
    """
    if not os.path.exists(directory):
        os.makedirs(directory)

def get_timestamp():
    """
    Get current timestamp as string
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def is_valid_eye_region(eye_coords, image_shape):
    """
    Check if eye region coordinates are valid
    """
    x, y, w, h = eye_coords
    
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        return False
    
    if x + w > image_shape[1] or y + h > image_shape[0]:
        return False
    
    return True

def sort_eyes_by_position(eyes):
    """
    Sort eyes by x-coordinate (left eye first)
    """
    if len(eyes) < 2:
        return eyes
    
    return sorted(eyes, key=lambda eye: eye[0])

def get_eye_center(eye_coords):
    """
    Get center point of eye region
    """
    x, y, w, h = eye_coords
    center_x = x + w // 2
    center_y = y + h // 2
    return (center_x, center_y)

def overlay_transparent(background, overlay, x, y):
    """
    Overlay a transparent image onto background
    """
    overlay_h, overlay_w = overlay.shape[:2]
    
    if x < 0 or y < 0 or x + overlay_w > background.shape[1] or y + overlay_h > background.shape[0]:
        return background
    
    # Extract the alpha channel from overlay
    if overlay.shape[2] == 4:
        alpha = overlay[:, :, 3] / 255.0
        overlay_rgb = overlay[:, :, :3]
    else:
        alpha = np.ones((overlay_h, overlay_w))
        overlay_rgb = overlay
    
    # Blend the overlay with the background
    for c in range(3):
        background[y:y+overlay_h, x:x+overlay_w, c] = (
            alpha * overlay_rgb[:, :, c] + 
            (1 - alpha) * background[y:y+overlay_h, x:x+overlay_w, c]
        )
    
    return background

class Timer:
    """
    Context manager for timing code execution
    """
    def __init__(self, name="Operation"):
        self.name = name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        self.end_time = time.time()
        elapsed = self.end_time - self.start_time
        print(f"{self.name} took {elapsed:.4f} seconds")
    
    def elapsed(self):
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        elif self.start_time:
            return time.time() - self.start_time
        return 0
