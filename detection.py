"""
Detection module for Iris Recognition System
Handles face detection, eye detection, and iris localization using OpenCV
"""

import cv2
import numpy as np
import config
from utils import load_cascade_classifier, validate_circle, crop_eye_region, is_valid_eye_region

class FaceDetector:
    """
    Class for detecting faces in images using Haar cascades
    """
    
    def __init__(self):
        """Initialize face detector with Haar cascade"""
        self.face_cascade = load_cascade_classifier(
            config.FACE_CASCADE_PATH, 
            config.USE_BUILTIN_CASCADES
        )
        self.scale_factor = 1.1
        self.min_neighbors = 5
        self.min_size = (30, 30)
    
    def detect_faces(self, image):
        """
        Detect faces in the image
        Returns list of face coordinates (x, y, w, h)
        """
        if self.face_cascade is None:
            print("Error: Face cascade classifier not loaded")
            return []
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size
        )
        
        return faces
    
    def detect_largest_face(self, image):
        """
        Detect and return the largest face in the image
        """
        faces = self.detect_faces(image)
        
        if len(faces) == 0:
            return None
        
        # Return the face with largest area
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        return largest_face


class EyeDetector:
    """
    Class for detecting eyes in images using Haar cascades
    """
    
    def __init__(self):
        """Initialize eye detector with Haar cascades"""
        self.eye_cascade = load_cascade_classifier(
            config.EYE_CASCADE_PATH,
            config.USE_BUILTIN_CASCADES
        )
        self.eyeglasses_cascade = load_cascade_classifier(
            config.EYEGLASSES_CASCADE_PATH,
            config.USE_BUILTIN_CASCADES
        )
        self.scale_factor = 1.1
        self.min_neighbors = 5
        self.min_size = (20, 20)
    
    def detect_eyes(self, image, region=None):
        """
        Detect eyes in the image or within a specific region
        Returns list of eye coordinates (x, y, w, h)
        """
        if self.eye_cascade is None:
            print("Error: Eye cascade classifier not loaded")
            return []
        
        # Crop to region if specified
        if region is not None:
            x, y, w, h = region
            image = image[y:y+h, x:x+w]
            offset_x, offset_y = x, y
        else:
            offset_x, offset_y = 0, 0
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect eyes
        eyes = self.eye_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size
        )
        
        # Adjust coordinates if region was cropped
        if region is not None:
            eyes = [(eye[0] + offset_x, eye[1] + offset_y, eye[2], eye[3]) for eye in eyes]
        
        return eyes
    
    def detect_eyes_with_glasses(self, image, region=None):
        """
        Detect eyes including those with glasses
        """
        eyes = self.detect_eyes(image, region)
        
        # If no eyes detected, try with eyeglasses cascade
        if len(eyes) == 0 and self.eyeglasses_cascade is not None:
            if region is not None:
                x, y, w, h = region
                image = image[y:y+h, x:x+w]
                offset_x, offset_y = x, y
            else:
                offset_x, offset_y = 0, 0
            
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            eyes = self.eyeglasses_cascade.detectMultiScale(
                gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors,
                minSize=self.min_size
            )
            
            if region is not None:
                eyes = [(eye[0] + offset_x, eye[1] + offset_y, eye[2], eye[3]) for eye in eyes]
        
        return eyes
    
    def filter_eyes_by_position(self, eyes, face_region):
        """
        Filter eyes to keep only those within the face region
        """
        filtered_eyes = []
        face_x, face_y, face_w, face_h = face_region
        
        for eye in eyes:
            eye_x, eye_y, eye_w, eye_h = eye
            eye_center_x = eye_x + eye_w // 2
            eye_center_y = eye_y + eye_h // 2
            
            # Check if eye center is within face region
            if (face_x <= eye_center_x <= face_x + face_w and
                face_y <= eye_center_y <= face_y + face_h):
                filtered_eyes.append(eye)
        
        return filtered_eyes


class IrisDetector:
    """
    Class for detecting and localizing iris in eye regions
    """
    
    def __init__(self):
        """Initialize iris detector with configuration parameters"""
        self.min_radius = config.MIN_IRIS_RADIUS
        self.max_radius = config.MAX_IRIS_RADIUS
        self.canny_threshold_1 = config.CANNY_THRESHOLD_1
        self.canny_threshold_2 = config.CANNY_THRESHOLD_2
        self.hough_dp = config.HOUGH_CIRCLE_DP
        self.hough_min_dist = config.HOUGH_CIRCLE_MIN_DIST
        self.circle_threshold = config.IRIS_CIRCLE_THRESHOLD
    
    def detect_iris_circles(self, eye_region):
        """
        Detect iris circles using Hough circle transform
        Returns list of circles (x, y, radius)
        """
        # Convert to grayscale if needed
        if len(eye_region.shape) == 3:
            gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        else:
            gray = eye_region
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)
        
        # Detect circles using Hough transform
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=self.hough_dp,
            minDist=self.hough_min_dist,
            param1=self.canny_threshold_1,
            param2=self.circle_threshold,
            minRadius=self.min_radius,
            maxRadius=self.max_radius
        )
        
        if circles is None:
            return []
        
        # Convert to integer coordinates
        circles = np.round(circles[0, :]).astype("int")
        
        # Validate circles
        valid_circles = []
        for circle in circles:
            if validate_circle(circle, self.min_radius, self.max_radius, eye_region.shape):
                valid_circles.append(tuple(circle))
        
        return valid_circles
    
    def detect_iris_contours(self, eye_region):
        """
        Detect iris using contour detection
        Returns list of iris regions
        """
        # Convert to grayscale
        if len(eye_region.shape) == 3:
            gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        else:
            gray = eye_region
        
        # Apply threshold
        _, threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by circularity and size
        iris_regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            if perimeter == 0:
                continue
            
            circularity = 4 * np.pi * area / (perimeter ** 2)
            
            # Check if contour is circular enough
            if circularity > 0.7:
                # Get bounding circle
                (x, y), radius = cv2.minEnclosingCircle(contour)
                radius = int(radius)
                
                if self.min_radius <= radius <= self.max_radius:
                    iris_regions.append((int(x), int(y), radius))
        
        return iris_regions
    
    def detect_pupil(self, eye_region):
        """
        Detect pupil (dark center of iris)
        Returns pupil circle (x, y, radius) or None
        """
        # Convert to grayscale
        if len(eye_region.shape) == 3:
            gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        else:
            gray = eye_region
        
        # Apply threshold to find dark regions
        _, threshold = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
        
        # Find contours
        contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Find the largest dark circular region (pupil)
        max_area = 0
        pupil_circle = None
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area > max_area:
                (x, y), radius = cv2.minEnclosingCircle(contour)
                radius = int(radius)
                
                # Validate pupil size
                if 5 <= radius <= 30:
                    max_area = area
                    pupil_circle = (int(x), int(y), radius)
        
        return pupil_circle
    
    def refine_iris_location(self, eye_region, initial_circle):
        """
        Refine iris location using additional processing
        """
        if initial_circle is None:
            return None
        
        x, y, r = initial_circle
        
        # Create mask for iris region
        mask = np.zeros(eye_region.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x, y), r, 255, -1)
        
        # Apply mask to get iris region
        if len(eye_region.shape) == 3:
            iris_region = cv2.bitwise_and(eye_region, eye_region, mask=mask)
        else:
            iris_region = cv2.bitwise_and(eye_region, eye_region, mask=mask)
        
        return initial_circle


class IrisDetectionSystem:
    """
    Main class for iris detection system
    Coordinates face, eye, and iris detection
    """
    
    def __init__(self):
        """Initialize all detectors"""
        self.face_detector = FaceDetector()
        self.eye_detector = EyeDetector()
        self.iris_detector = IrisDetector()
        
        # Detection results storage
        self.current_face = None
        self.current_eyes = []
        self.current_iris = []
    
    def detect_all(self, image):
        """
        Perform complete detection pipeline
        Returns dictionary with all detection results
        """
        results = {
            'face': None,
            'eyes': [],
            'iris': []
        }
        
        # Step 1: Detect face
        if config.ENABLE_FACE_DETECTION:
            face = self.face_detector.detect_largest_face(image)
            if face is not None:
                results['face'] = face
                self.current_face = face
                
                # Step 2: Detect eyes within face region
                if config.ENABLE_EYE_DETECTION:
                    eyes = self.eye_detector.detect_eyes_with_glasses(image, face)
                    eyes = self.eye_detector.filter_eyes_by_position(eyes, face)
                    results['eyes'] = eyes
                    self.current_eyes = eyes
                    
                    # Step 3: Detect iris for each eye
                    if config.ENABLE_IRIS_DETECTION:
                        iris_results = []
                        for eye in eyes:
                            if is_valid_eye_region(eye, image.shape):
                                eye_img = crop_eye_region(image, eye)
                                iris_circles = self.iris_detector.detect_iris_circles(eye_img)
                                
                                # Adjust iris coordinates to full image
                                for iris in iris_circles:
                                    iris_x, iris_y, iris_r = iris
                                    eye_x, eye_y, eye_w, eye_h = eye
                                    # Add offset from eye region
                                    full_iris_x = eye_x + iris_x
                                    full_iris_y = eye_y + iris_y
                                    iris_results.append((full_iris_x, full_iris_y, iris_r))
                        
                        results['iris'] = iris_results
                        self.current_iris = iris_results
        else:
            # If face detection is disabled, try to detect eyes in full image
            if config.ENABLE_EYE_DETECTION:
                eyes = self.eye_detector.detect_eyes_with_glasses(image)
                results['eyes'] = eyes
                self.current_eyes = eyes
                
                if config.ENABLE_IRIS_DETECTION:
                    iris_results = []
                    for eye in eyes:
                        if is_valid_eye_region(eye, image.shape):
                            eye_img = crop_eye_region(image, eye)
                            iris_circles = self.iris_detector.detect_iris_circles(eye_img)
                            
                            for iris in iris_circles:
                                iris_x, iris_y, iris_r = iris
                                eye_x, eye_y, eye_w, eye_h = eye
                                full_iris_x = eye_x + iris_x
                                full_iris_y = eye_y + iris_y
                                iris_results.append((full_iris_x, full_iris_y, iris_r))
                    
                    results['iris'] = iris_results
                    self.current_iris = iris_results
        
        return results
    
    def get_detection_summary(self):
        """
        Get summary of current detection results
        """
        return {
            'face_detected': self.current_face is not None,
            'eyes_detected': len(self.current_eyes),
            'iris_detected': len(self.current_iris)
        }
    
    def reset(self):
        """
        Reset detection results
        """
        self.current_face = None
        self.current_eyes = []
        self.current_iris = []


# Convenience functions
def detect_face(image):
    """Quick face detection"""
    detector = FaceDetector()
    return detector.detect_largest_face(image)

def detect_eyes(image, face_region=None):
    """Quick eye detection"""
    detector = EyeDetector()
    return detector.detect_eyes_with_glasses(image, face_region)

def detect_iris(eye_region):
    """Quick iris detection"""
    detector = IrisDetector()
    return detector.detect_iris_circles(eye_region)
