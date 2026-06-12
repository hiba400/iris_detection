"""
Main module for Iris Recognition System
Coordinates all components and provides real-time webcam processing
"""

import cv2
import numpy as np
import time
import sys
import os
from datetime import datetime

import config
from utils import setup_logging, calculate_fps, Timer, save_result, load_database, save_database
from preprocessing import ImagePreprocessor
from detection import IrisDetectionSystem
from drawing import ResultDrawer, OverlayDrawer

class IrisRecognitionSystem:
    """
    Main class for the iris recognition system
    Coordinates detection, preprocessing, and display
    """
    
    def __init__(self):
        """Initialize the iris recognition system"""
        self.logger = setup_logging(config.LOG_FILE)
        self.logger.info("Initializing Iris Recognition System")
        
        # Initialize components
        self.preprocessor = ImagePreprocessor()
        self.detection_system = IrisDetectionSystem()
        self.result_drawer = ResultDrawer()
        self.overlay_drawer = OverlayDrawer()
        
        # Camera setup
        self.cap = None
        self.camera_index = config.CAMERA_INDEX
        
        # Performance tracking
        self.frame_count = 0
        self.start_time = time.time()
        self.fps = 0
        
        # State management
        self.is_running = False
        self.current_frame = None
        self.detection_results = None
        
        # Scanning state
        self.is_scanning = False
        self.scan_progress = 0
        self.scan_start_time = None
        
        self.logger.info("System initialized successfully")
    
    def initialize_camera(self):
        """
        Initialize webcam camera
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            
            if not self.cap.isOpened():
                self.logger.error(f"Failed to open camera at index {self.camera_index}")
                return False
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
            
            actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            
            self.logger.info(f"Camera initialized: {actual_width}x{actual_height} @ {actual_fps} FPS")
            return True
            
        except Exception as e:
            self.logger.error(f"Error initializing camera: {e}")
            return False
    
    def process_frame(self, frame):
        """
        Process a single frame through the detection pipeline
        """
        with Timer("Frame Processing"):
            # Resize if needed for performance
            if config.PROCESSING_SCALE != 1.0:
                frame = cv2.resize(frame, None, fx=config.PROCESSING_SCALE, 
                                   fy=config.PROCESSING_SCALE)
            
            # Preprocess frame
            preprocessed = self.preprocessor.preprocess_for_iris_detection(frame)
            
            # Detect face, eyes, and iris
            results = self.detection_system.detect_all(preprocessed)
            
            # Scale results back to original size if processing was scaled
            if config.PROCESSING_SCALE != 1.0:
                scale = 1.0 / config.PROCESSING_SCALE
                if results.get('face'):
                    x, y, w, h = results['face']
                    results['face'] = (int(x * scale), int(y * scale), 
                                       int(w * scale), int(h * scale))
                
                results['eyes'] = [(int(x * scale), int(y * scale), 
                                   int(w * scale), int(h * scale)) 
                                  for x, y, w, h in results.get('eyes', [])]
                
                results['iris'] = [(int(x * scale), int(y * scale), int(r * scale)) 
                                  for x, y, r in results.get('iris', [])]
            
            return results
    
    def draw_results(self, frame, results):
        """
        Draw detection results on frame
        """
        # Draw detection results
        frame = self.result_drawer.draw_detection_results(frame, results)
        
        # Draw FPS
        if config.SHOW_FPS:
            frame = self.result_drawer.draw_fps(frame, self.fps)
        
        # Draw scanning effect if scanning
        if self.is_scanning:
            scan_line_y = int((time.time() - self.scan_start_time) * 200) % frame.shape[0]
            frame = self.result_drawer.draw_scanning_effect(frame, scan_line_y)
            
            # Draw progress
            progress = min(100, int((time.time() - self.scan_start_time) * 20))
            frame = self.result_drawer.draw_scanning_progress(frame, progress, "Scanning Iris...")
        
        return frame
    
    def run_detection_loop(self):
        """
        Main detection loop for real-time processing
        """
        self.logger.info("Starting detection loop")
        self.is_running = True
        
        try:
            while self.is_running:
                # Read frame from camera
                ret, frame = self.cap.read()
                
                if not ret:
                    self.logger.error("Failed to read frame from camera")
                    break
                
                self.current_frame = frame.copy()
                
                # Skip frames for performance if configured
                if config.SKIP_FRAMES > 0 and self.frame_count % (config.SKIP_FRAMES + 1) != 0:
                    self.frame_count += 1
                    continue
                
                # Process frame
                with Timer("Detection"):
                    self.detection_results = self.process_frame(frame)
                
                # Draw results
                display_frame = self.draw_results(frame.copy(), self.detection_results)
                
                # Resize for display if needed
                if config.DISPLAY_WIDTH != config.CAMERA_WIDTH or \
                   config.DISPLAY_HEIGHT != config.CAMERA_HEIGHT:
                    display_frame = cv2.resize(display_frame, 
                                               (config.DISPLAY_WIDTH, config.DISPLAY_HEIGHT))
                
                # Display frame
                cv2.imshow('Iris Recognition System', display_frame)
                
                # Calculate FPS
                self.frame_count += 1
                if self.frame_count % 30 == 0:
                    self.fps = calculate_fps(self.frame_count, self.start_time)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.logger.info("Quit requested by user")
                    break
                elif key == ord('s'):
                    self.start_scan()
                elif key == ord('e'):
                    self.enroll_current_iris()
                elif key == ord('r'):
                    self.detection_system.reset()
                elif key == ord('f'):
                    # Save current frame
                    if config.SAVE_RESULTS:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        save_result(display_frame, config.OUTPUT_DIR, 
                                  f"detection_{timestamp}.jpg")
                        self.logger.info(f"Frame saved to {config.OUTPUT_DIR}")
        
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        except Exception as e:
            self.logger.error(f"Error in detection loop: {e}")
        finally:
            self.cleanup()
    
    def start_scan(self):
        """
        Start iris scanning process
        """
        self.is_scanning = True
        self.scan_start_time = time.time()
        self.logger.info("Starting iris scan")
    
    def stop_scan(self):
        """
        Stop iris scanning process
        """
        self.is_scanning = False
        self.logger.info("Stopping iris scan")
    
    def get_scan_result(self):
        """
        Get scan result based on current detections
        """
        if self.detection_results is None:
            return None
        
        summary = self.detection_system.get_detection_summary()
        
        # Simple logic: if iris detected, grant access
        if summary['iris_detected'] > 0:
            confidence = 85 + np.random.random() * 14
            return {
                'status': 'granted',
                'confidence': confidence,
                'iris_count': summary['iris_detected']
            }
        else:
            confidence = 20 + np.random.random() * 30
            return {
                'status': 'denied',
                'confidence': confidence,
                'iris_count': summary['iris_detected']
            }
        
    def enroll_current_iris(self):
        """Enroll the currently detected iris.
        Saves an iris patch image and records it in the JSON database.
        """
        # Verify detection results contain an iris region
        if not (self.detection_results and self.detection_results.get('iris')):
            self.logger.warning("No iris detected to enroll")
            return

        # Use the first detected iris (x, y, radius)
        ix, iy, ir = self.detection_results['iris'][0]

        # Compute bounding box of the iris patch, ensuring it stays within frame bounds
        img_h, img_w = self.current_frame.shape[:2]
        x_start = max(ix - ir, 0)
        y_start = max(iy - ir, 0)
        x_end = min(ix + ir, img_w)
        y_end = min(iy + ir, img_h)
        patch = self.current_frame[y_start:y_end, x_start:x_end]

        if patch.size == 0:
            self.logger.warning("Extracted iris patch is empty, enrollment aborted")
            return

        # Save patch image with timestamped filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"iris_enroll_{timestamp}.jpg"
        save_result(patch, config.OUTPUT_DIR, filename)

        # Update the JSON database with the new enrollment entry
        db = load_database(config.DATABASE_PATH)
        entry = {"timestamp": timestamp, "file": filename}
        db.setdefault("enrollments", []).append(entry)
        save_database(db, config.DATABASE_PATH)
        self.logger.info(f"Enrolled iris saved as {filename}")
    
    def cleanup(self):
        """
        Cleanup resources
        """
        self.logger.info("Cleaning up resources")
        self.is_running = False
        
        if self.cap is not None:
            self.cap.release()
        
        cv2.destroyAllWindows()
        self.logger.info("Cleanup complete")
    
    def run(self):
        """
        Main entry point for running the system
        """
        self.logger.info("Starting Iris Recognition System")
        
        # Initialize camera
        if not self.initialize_camera():
            self.logger.error("Failed to initialize camera. Exiting.")
            return
        
        # Run detection loop
        self.run_detection_loop()


def main():
    """
    Main function to run the iris recognition system
    """
    print("=" * 60)
    print("Iris Recognition System")
    print("=" * 60)
    print("Controls:")
    print("  'q' - Quit")
    print("  's' - Start scan")
    print("  'r' - Reset detection")
    print("  'f' - Save frame")
    print("=" * 60)
    
    # Create and run system
    system = IrisRecognitionSystem()
    system.run()


if __name__ == "__main__":
    main()
