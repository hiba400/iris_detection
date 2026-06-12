"""
Drawing module for Iris Recognition System
Handles drawing of detection results: circles, rectangles, text, and overlays
"""

import cv2
import numpy as np
import config

class ResultDrawer:
    """
    Class for drawing detection results on images
    """
    
    def __init__(self):
        """Initialize drawer with configuration parameters"""
        self.color_face = config.COLOR_FACE
        self.color_eye = config.COLOR_EYE
        self.color_iris = config.COLOR_IRIS
        self.color_pupil = config.COLOR_PUPIL
        self.color_text = config.COLOR_TEXT
        self.color_success = config.COLOR_SUCCESS
        self.color_failure = config.COLOR_FAILURE
        
        self.line_thickness = config.LINE_THICKNESS
        self.circle_thickness = config.CIRCLE_THICKNESS
        self.font_face = config.FONT_FACE
        self.font_scale = config.FONT_SCALE
        self.font_thickness = config.FONT_THICKNESS
    
    def draw_face(self, image, face_coords, label="FACE"):
        """
        Draw rectangle around detected face
        """
        if face_coords is None:
            return image
        
        x, y, w, h = face_coords
        
        # Draw rectangle
        cv2.rectangle(image, (x, y), (x + w, y + h), self.color_face, self.line_thickness)
        
        # Draw label
        if label:
            self.draw_label(image, label, (x, y - 10), self.color_face)
        
        return image
    
    def draw_eye(self, image, eye_coords, label="EYE"):
        """
        Draw rectangle around detected eye
        """
        if eye_coords is None:
            return image
        
        x, y, w, h = eye_coords
        
        # Draw rectangle
        cv2.rectangle(image, (x, y), (x + w, y + h), self.color_eye, self.line_thickness)
        
        # Draw label
        if label:
            self.draw_label(image, label, (x, y - 10), self.color_eye)
        
        return image
    
    def draw_iris(self, image, iris_circle, label="IRIS"):
        """
        Draw circle around detected iris
        """
        if iris_circle is None:
            return image
        
        x, y, r = iris_circle
        
        # Draw circle
        cv2.circle(image, (x, y), r, self.color_iris, self.circle_thickness)
        
        # Draw center point
        cv2.circle(image, (x, y), 2, self.color_iris, -1)
        
        # Draw label
        if label:
            self.draw_label(image, label, (x - r, y - r - 10), self.color_iris)
        
        return image
    
    def draw_pupil(self, image, pupil_circle, label="PUPIL"):
        """
        Draw circle around detected pupil
        """
        if pupil_circle is None:
            return image
        
        x, y, r = pupil_circle
        
        # Draw filled circle
        cv2.circle(image, (x, y), r, self.color_pupil, -1)
        
        # Draw label
        if label:
            self.draw_label(image, label, (x - r, y - r - 10), self.color_pupil)
        
        return image
    
    def draw_label(self, image, text, position, color, bg_color=None):
        """
        Draw text label with optional background
        """
        x, y = position
        
        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(
            text, 
            self.font_face, 
            self.font_scale, 
            self.font_thickness
        )
        
        # Draw background if specified
        if bg_color is not None:
            cv2.rectangle(
                image, 
                (x, y - text_height - baseline - 5),
                (x + text_width, y + 5),
                bg_color,
                -1
            )
        
        # Draw text
        cv2.putText(
            image,
            text,
            (x, y),
            self.font_face,
            self.font_scale,
            color,
            self.font_thickness
        )
        
        return image
    
    def draw_detection_results(self, image, results):
        """
        Draw all detection results on image
        """
        # Draw face
        if results.get('face'):
            self.draw_face(image, results['face'], "FACE")
        
        # Draw eyes
        for i, eye in enumerate(results.get('eyes', [])):
            label = f"EYE {i+1}"
            self.draw_eye(image, eye, label)
        
        # Draw iris
        for i, iris in enumerate(results.get('iris', [])):
            label = f"IRIS {i+1}"
            self.draw_iris(image, iris, label)
        
        return image
    
    def draw_fps(self, image, fps):
        """
        Draw FPS counter on image
        """
        if config.SHOW_FPS:
            fps_text = f"FPS: {fps:.1f}"
            self.draw_label(image, fps_text, (10, 30), self.color_text, (0, 0, 0))
        
        return image
    
    def draw_status(self, image, status, success=True):
        """
        Draw status message on image
        """
        color = self.color_success if success else self.color_failure
        self.draw_label(image, status, (10, 70), color, (0, 0, 0))
        
        return image
    
    def draw_info_panel(self, image, info_dict):
        """
        Draw information panel with multiple lines
        """
        if not config.SHOW_DEBUG_INFO:
            return image
        
        y_offset = 30
        for key, value in info_dict.items():
            text = f"{key}: {value}"
            self.draw_label(image, text, (10, y_offset), self.color_text, (0, 0, 0))
            y_offset += 30
        
        return image
    
    def draw_crosshair(self, image, center, size=20, color=None):
        """
        Draw crosshair at specified center point
        """
        if color is None:
            color = self.color_iris
        
        x, y = center
        
        # Draw horizontal line
        cv2.line(image, (x - size, y), (x + size, y), color, 1)
        
        # Draw vertical line
        cv2.line(image, (x, y - size), (x, y + size), color, 1)
        
        return image
    
    def draw_scanning_effect(self, image, scan_line_y):
        """
        Draw scanning line effect
        """
        height = image.shape[0]
        
        # Draw horizontal scan line
        cv2.line(image, (0, scan_line_y), (image.shape[1], scan_line_y), 
                 self.color_iris, 2)
        
        # Draw gradient effect above and below scan line
        overlay = image.copy()
        alpha = 0.3
        
        # Darken areas away from scan line
        cv2.rectangle(overlay, (0, 0), (image.shape[1], scan_line_y - 50), 
                     (0, 0, 0), -1)
        cv2.rectangle(overlay, (0, scan_line_y + 50), (image.shape[1], height), 
                     (0, 0, 0), -1)
        
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
        
        return image
    
    def draw_access_granted(self, image, confidence=None):
        """
        Draw ACCESS GRANTED message
        """
        text = "ACCESS GRANTED"
        if confidence:
            text += f" ({confidence:.1f}%)"
        
        # Draw large text in center
        center_x = image.shape[1] // 2
        center_y = image.shape[0] // 2
        
        # Draw background rectangle
        (text_width, text_height), _ = cv2.getTextSize(
            text, self.font_face, self.font_scale * 2, self.font_thickness * 2
        )
        
        cv2.rectangle(
            image,
            (center_x - text_width // 2 - 20, center_y - text_height // 2 - 20),
            (center_x + text_width // 2 + 20, center_y + text_height // 2 + 20),
            self.color_success,
            -1
        )
        
        # Draw text
        cv2.putText(
            image,
            text,
            (center_x - text_width // 2, center_y + text_height // 2),
            self.font_face,
            self.font_scale * 2,
            (0, 0, 0),
            self.font_thickness * 2
        )
        
        return image
    
    def draw_access_denied(self, image, confidence=None):
        """
        Draw ACCESS DENIED message
        """
        text = "ACCESS DENIED"
        if confidence:
            text += f" ({confidence:.1f}%)"
        
        # Draw large text in center
        center_x = image.shape[1] // 2
        center_y = image.shape[0] // 2
        
        # Draw background rectangle
        (text_width, text_height), _ = cv2.getTextSize(
            text, self.font_face, self.font_scale * 2, self.font_thickness * 2
        )
        
        cv2.rectangle(
            image,
            (center_x - text_width // 2 - 20, center_y - text_height // 2 - 20),
            (center_x + text_width // 2 + 20, center_y + text_height // 2 + 20),
            self.color_failure,
            -1
        )
        
        # Draw text
        cv2.putText(
            image,
            text,
            (center_x - text_width // 2, center_y + text_height // 2),
            self.font_face,
            self.font_scale * 2,
            (255, 255, 255),
            self.font_thickness * 2
        )
        
        return image
    
    def draw_scanning_progress(self, image, progress, message="Scanning..."):
        """
        Draw scanning progress bar
        """
        # Draw progress bar background
        bar_width = 300
        bar_height = 20
        bar_x = (image.shape[1] - bar_width) // 2
        bar_y = image.shape[0] - 50
        
        cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
                     (100, 100, 100), -1)
        
        # Draw progress fill
        fill_width = int(bar_width * progress / 100)
        cv2.rectangle(image, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height),
                     self.color_iris, -1)
        
        # Draw message
        self.draw_label(image, message, (bar_x, bar_y - 10), self.color_text, (0, 0, 0))
        
        return image
    
    def draw_iris_pattern(self, image, iris_circle, pattern_overlay):
        """
        Draw iris pattern overlay on detected iris
        """
        if iris_circle is None or pattern_overlay is None:
            return image
        
        x, y, r = iris_circle
        
        # Resize pattern overlay to match iris size
        pattern_resized = cv2.resize(pattern_overlay, (r * 2, r * 2))
        
        # Create circular mask
        mask = np.zeros((r * 2, r * 2), dtype=np.uint8)
        cv2.circle(mask, (r, r), r, 255, -1)
        
        # Apply mask to pattern
        pattern_masked = cv2.bitwise_and(pattern_resized, pattern_resized, mask=mask)
        
        # Blend pattern onto image
        roi = image[y-r:y+r, x-r:x+r]
        if roi.shape == pattern_masked.shape:
            blended = cv2.addWeighted(roi, 0.7, pattern_masked, 0.3, 0)
            image[y-r:y+r, x-r:x+r] = blended
        
        return image
    
    def draw_landmarks(self, image, landmarks, color=None):
        """
        Draw facial landmarks
        """
        if color is None:
            color = self.color_eye
        
        for landmark in landmarks:
            x, y = landmark
            cv2.circle(image, (x, y), 2, color, -1)
        
        return image
    
    def draw_connection_lines(self, image, points, color=None):
        """
        Draw lines connecting points
        """
        if color is None:
            color = self.color_eye
        
        for i in range(len(points) - 1):
            cv2.line(image, points[i], points[i + 1], color, 1)
        
        return image


class OverlayDrawer:
    """
    Class for drawing decorative overlays and effects
    """
    
    def __init__(self):
        """Initialize overlay drawer"""
        self.color = (0, 212, 255)  # Cyan color
        self.thickness = 2
    
    def draw_corner_brackets(self, image, rect, size=30):
        """
        Draw corner brackets around a rectangle
        """
        x, y, w, h = rect
        
        # Top-left bracket
        cv2.line(image, (x, y + size), (x, y), self.color, self.thickness)
        cv2.line(image, (x, y), (x + size, y), self.color, self.thickness)
        
        # Top-right bracket
        cv2.line(image, (x + w - size, y), (x + w, y), self.color, self.thickness)
        cv2.line(image, (x + w, y), (x + w, y + size), self.color, self.thickness)
        
        # Bottom-left bracket
        cv2.line(image, (x, y + h - size), (x, y + h), self.color, self.thickness)
        cv2.line(image, (x, y + h), (x + size, y + h), self.color, self.thickness)
        
        # Bottom-right bracket
        cv2.line(image, (x + w - size, y + h), (x + w, y + h), self.color, self.thickness)
        cv2.line(image, (x + w, y + h), (x + w, y + h - size), self.color, self.thickness)
        
        return image
    
    def draw_target_reticle(self, image, center, radius=50):
        """
        Draw target reticle (crosshair with circle)
        """
        x, y = center
        
        # Draw circle
        cv2.circle(image, center, radius, self.color, 1)
        
        # Draw crosshair
        cv2.line(image, (x - radius - 10, y), (x + radius + 10, y), self.color, 1)
        cv2.line(image, (x, y - radius - 10), (x, y + radius + 10), self.color, 1)
        
        # Draw corner markers
        marker_size = 10
        # Top
        cv2.line(image, (x - marker_size, y - radius), (x + marker_size, y - radius), self.color, 2)
        # Bottom
        cv2.line(image, (x - marker_size, y + radius), (x + marker_size, y + radius), self.color, 2)
        # Left
        cv2.line(image, (x - radius, y - marker_size), (x - radius, y + marker_size), self.color, 2)
        # Right
        cv2.line(image, (x + radius, y - marker_size), (x + radius, y + marker_size), self.color, 2)
        
        return image
    
    def draw_grid_overlay(self, image, grid_size=50):
        """
        Draw grid overlay on image
        """
        height, width = image.shape[:2]
        
        # Draw vertical lines
        for x in range(0, width, grid_size):
            cv2.line(image, (x, 0), (x, height), self.color, 1)
        
        # Draw horizontal lines
        for y in range(0, height, grid_size):
            cv2.line(image, (0, y), (width, y), self.color, 1)
        
        return image


# Convenience functions
def draw_face(image, face_coords, label="FACE"):
    """Quick face drawing"""
    drawer = ResultDrawer()
    return drawer.draw_face(image, face_coords, label)

def draw_eye(image, eye_coords, label="EYE"):
    """Quick eye drawing"""
    drawer = ResultDrawer()
    return drawer.draw_eye(image, eye_coords, label)

def draw_iris(image, iris_circle, label="IRIS"):
    """Quick iris drawing"""
    drawer = ResultDrawer()
    return drawer.draw_iris(image, iris_circle, label)

def draw_results(image, results):
    """Quick results drawing"""
    drawer = ResultDrawer()
    return drawer.draw_detection_results(image, results)
