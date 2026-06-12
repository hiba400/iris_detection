"""
Preprocessing module for Iris Recognition System
Handles image preprocessing steps: grayscale conversion, histogram equalization, 
noise reduction, and edge detection
"""

import cv2
import numpy as np
import config

class ImagePreprocessor:
    """
    Class for preprocessing images for iris detection
    """
    
    def __init__(self):
        """Initialize preprocessor with configuration parameters"""
        self.gaussian_kernel = config.GAUSSIAN_KERNEL_SIZE
        self.gaussian_sigma = config.GAUSSIAN_SIGMA
        self.median_blur_kernel = config.MEDIAN_BLUR_KERNEL
        self.bilateral_d = config.BILATERAL_FILTER_D
        self.bilateral_sigma_color = config.BILATERAL_FILTER_SIGMA_COLOR
        self.bilateral_sigma_space = config.BILATERAL_FILTER_SIGMA_SPACE
    
    def convert_to_grayscale(self, image):
        """
        Convert image to grayscale
        """
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def apply_histogram_equalization(self, image):
        """
        Apply histogram equalization to improve contrast
        """
        if len(image.shape) == 3:
            # Convert to LAB color space and equalize L channel
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = cv2.equalizeHist(l)
            lab = cv2.merge([l, a, b])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            # Grayscale image
            return cv2.equalizeHist(image)
    
    def apply_clahe(self, image, clip_limit=2.0, tile_grid_size=(8, 8)):
        """
        Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
        Better than standard histogram equalization for preserving local details
        """
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        
        if len(image.shape) == 3:
            # Convert to LAB color space and apply CLAHE to L channel
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = clahe.apply(l)
            lab = cv2.merge([l, a, b])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            # Grayscale image
            return clahe.apply(image)
    
    def reduce_noise_gaussian(self, image):
        """
        Apply Gaussian blur for noise reduction
        """
        return cv2.GaussianBlur(image, self.gaussian_kernel, self.gaussian_sigma)
    
    def reduce_noise_median(self, image):
        """
        Apply median blur for noise reduction (effective for salt-and-pepper noise)
        """
        return cv2.medianBlur(image, self.median_blur_kernel)
    
    def reduce_noise_bilateral(self, image):
        """
        Apply bilateral filter for noise reduction while preserving edges
        """
        return cv2.bilateralFilter(image, self.bilateral_d, 
                                   self.bilateral_sigma_color, 
                                   self.bilateral_sigma_space)
    
    def detect_edges_canny(self, image, threshold1=None, threshold2=None):
        """
        Detect edges using Canny edge detection
        """
        if threshold1 is None:
            threshold1 = config.CANNY_THRESHOLD_1
        if threshold2 is None:
            threshold2 = config.CANNY_THRESHOLD_2
        
        # Ensure image is grayscale
        if len(image.shape) == 3:
            gray = self.convert_to_grayscale(image)
        else:
            gray = image
        
        # Apply Gaussian blur before edge detection
        blurred = self.reduce_noise_gaussian(gray)
        
        # Detect edges
        edges = cv2.Canny(blurred, threshold1, threshold2)
        
        return edges
    
    def detect_edges_sobel(self, image):
        """
        Detect edges using Sobel operator
        """
        # Ensure image is grayscale
        if len(image.shape) == 3:
            gray = self.convert_to_grayscale(image)
        else:
            gray = image
        
        # Apply Gaussian blur
        blurred = self.reduce_noise_gaussian(gray)
        
        # Calculate gradients
        sobel_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        
        # Calculate magnitude
        magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        magnitude = np.uint8(magnitude / magnitude.max() * 255)
        
        return magnitude
    
    def apply_morphological_operations(self, image, operation='opening', kernel_size=(5, 5)):
        """
        Apply morphological operations for noise removal and gap filling
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
        
        if operation == 'opening':
            return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        elif operation == 'closing':
            return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
        elif operation == 'erosion':
            return cv2.erode(image, kernel)
        elif operation == 'dilation':
            return cv2.dilate(image, kernel)
        else:
            return image
    
    def enhance_contrast(self, image, alpha=1.5, beta=0):
        """
        Enhance contrast using alpha and beta values
        alpha: contrast control (1.0-3.0)
        beta: brightness control (0-100)
        """
        return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    
    def apply_gamma_correction(self, image, gamma=1.0):
        """
        Apply gamma correction for brightness adjustment
        """
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
        return cv2.LUT(image, table)
    
    def sharpen_image(self, image):
        """
        Sharpen image using unsharp masking
        """
        if len(image.shape) == 3:
            # Color image
            gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
            sharpened = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)
        else:
            # Grayscale image
            gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
            sharpened = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)
        
        return sharpened
    
    def normalize_image(self, image):
        """
        Normalize image to range [0, 255]
        """
        return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    
    def preprocess_for_iris_detection(self, image):
        """
        Complete preprocessing pipeline for iris detection
        Applies all preprocessing steps in optimal order
        """
        # Step 1: Convert to grayscale
        gray = self.convert_to_grayscale(image)
        
        # Step 2: Apply CLAHE for better contrast
        enhanced = self.apply_clahe(gray)
        
        # Step 3: Reduce noise using bilateral filter (preserves edges)
        denoised = self.reduce_noise_bilateral(enhanced)
        
        # Step 4: Apply Gaussian blur for additional smoothing
        smoothed = self.reduce_noise_gaussian(denoised)
        
        # Step 5: Optional: Sharpen image
        sharpened = self.sharpen_image(smoothed)
        
        return sharpened
    
    def preprocess_for_edge_detection(self, image):
        """
        Preprocessing pipeline optimized for edge detection
        """
        # Convert to grayscale
        gray = self.convert_to_grayscale(image)
        
        # Apply CLAHE
        enhanced = self.apply_clahe(gray)
        
        # Reduce noise
        denoised = self.reduce_noise_gaussian(enhanced)
        
        # Detect edges
        edges = self.detect_edges_canny(denoised)
        
        return edges
    
    def preprocess_eye_region(self, eye_region):
        """
        Specialized preprocessing for eye regions
        """
        # Convert to grayscale
        gray = self.convert_to_grayscale(eye_region)
        
        # Apply CLAHE for better iris visibility
        enhanced = self.apply_clahe(gray, clip_limit=3.0, tile_grid_size=(4, 4))
        
        # Reduce noise while preserving edges
        denoised = self.reduce_noise_bilateral(enhanced)
        
        # Apply gamma correction to improve contrast
        gamma_corrected = self.apply_gamma_correction(denoised, gamma=1.2)
        
        # Sharpen to enhance iris patterns
        sharpened = self.sharpen_image(gamma_corrected)
        
        return sharpened
    
    def remove_eyelashes(self, image):
        """
        Attempt to remove eyelashes using morphological operations
        """
        # Apply morphological opening to remove thin lines (eyelashes)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        
        return opened
    
    def adjust_brightness(self, image, target_brightness=128):
        """
        Adjust image brightness to target level
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        current_brightness = np.mean(gray)
        if current_brightness == 0:
            return image
        
        alpha = target_brightness / current_brightness
        adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=0)
        
        return adjusted
    
    def apply_threshold(self, image, threshold_value=127, max_value=255, threshold_type=cv2.THRESH_BINARY):
        """
        Apply thresholding to create binary image
        """
        if len(image.shape) == 3:
            gray = self.convert_to_grayscale(image)
        else:
            gray = image
        
        _, thresholded = cv2.threshold(gray, threshold_value, max_value, threshold_type)
        return thresholded
    
    def apply_adaptive_threshold(self, image, max_value=255, adaptive_method=cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                threshold_type=cv2.THRESH_BINARY, block_size=11, C=2):
        """
        Apply adaptive thresholding for varying lighting conditions
        """
        if len(image.shape) == 3:
            gray = self.convert_to_grayscale(image)
        else:
            gray = image
        
        thresholded = cv2.adaptiveThreshold(gray, max_value, adaptive_method, 
                                           threshold_type, block_size, C)
        return thresholded


# Convenience functions for quick preprocessing
def quick_preprocess(image):
    """
    Quick preprocessing with default parameters
    """
    preprocessor = ImagePreprocessor()
    return preprocessor.preprocess_for_iris_detection(image)

def preprocess_eye(image):
    """
    Quick preprocessing for eye regions
    """
    preprocessor = ImagePreprocessor()
    return preprocessor.preprocess_eye_region(image)

def get_edges(image):
    """
    Quick edge detection
    """
    preprocessor = ImagePreprocessor()
    return preprocessor.preprocess_for_edge_detection(image)
