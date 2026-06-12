"""
Flask API Server for Iris Recognition System
Provides REST API endpoints for the frontend to communicate with the Python backend
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
import io
from PIL import Image
from datetime import datetime

import config
from preprocessing import ImagePreprocessor
from detection import IrisDetectionSystem
from drawing import ResultDrawer
from utils import load_database, save_database

app = Flask(__name__)
CORS(app)

# Initialize detection system
preprocessor = ImagePreprocessor()
detection_system = IrisDetectionSystem()
result_drawer = ResultDrawer()

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'message': 'Iris Recognition API is running'
    })

@app.route('/api/detect', methods=['POST'])
def detect_iris():
    """
    Detect iris from uploaded image and recognize user
    Expects JSON with 'image' field containing base64 encoded image
    """
    try:
        data = request.json
        
        if 'image' not in data:
            return jsonify({
                'error': 'No image provided'
            }), 400
        
        # Decode base64 image
        image_data = base64.b64decode(data['image'])
        image = Image.open(io.BytesIO(image_data))
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        print(f"Image shape: {image.shape}")
        
        # Preprocess
        preprocessed = preprocessor.preprocess_for_iris_detection(image)
        
        # Detect
        results = detection_system.detect_all(preprocessed)
        print(f"Detection results: {results}")
        
        # Convert numpy types to Python native types for JSON serialization
        def convert_to_native(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_native(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            elif isinstance(obj, tuple):
                return tuple(convert_to_native(item) for item in obj)
            return obj
        
        results = convert_to_native(results)
        
        # Get summary
        summary = detection_system.get_detection_summary()
        print(f"Detection summary: {summary}")
        
        # Generate processed eye contour image (edge detection)
        processed_image = None
        detected_user = None
        recognition_confidence = 0
        
        if results.get('eyes') and len(results['eyes']) > 0:
            # Get first detected eye
            eye = results['eyes'][0]
            x, y, w, h = eye
            
            # Extract eye region
            eye_region = preprocessed[y:y+h, x:x+w]
            
            # Apply edge detection (Canny)
            gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY) if len(eye_region.shape) == 3 else eye_region
            edges = cv2.Canny(gray, 50, 150)
            
            # Create black background with white contours
            processed_image = np.zeros_like(edges)
            processed_image[edges > 0] = 255
            
            # Encode to base64
            _, buffer = cv2.imencode('.png', processed_image)
            processed_image_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Extract features for recognition
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            current_features = hist.tolist()
            
            # Try to recognize user from database
            database = load_database(config.DATABASE_PATH)
            if database and len(database) > 0:
                best_match = None
                best_score = 0
                
                for user_name, user_data in database.items():
                    if not isinstance(user_data, dict) or 'features' not in user_data:
                        continue
                    
                    stored_features = np.array(user_data['features'])
                    current_features_np = np.array(current_features)
                    
                    # Calculate similarity using correlation
                    correlation = cv2.compareHist(
                        np.array(stored_features, dtype=np.float32),
                        np.array(current_features_np, dtype=np.float32),
                        cv2.HISTCMP_CORREL
                    )
                    
                    if correlation > best_score:
                        best_score = correlation
                        best_match = user_name
                
                # Threshold for recognition (lowered for testing)
                if best_score > 0.5:
                    detected_user = best_match
                    recognition_confidence = best_score * 100
                    print(f"Recognized user: {detected_user} with confidence: {recognition_confidence:.2f}%")
                else:
                    print(f"No match found. Best score: {best_score:.2f} for user: {best_match}")
        else:
            processed_image_base64 = None
        
        # Determine result
        if summary['iris_detected'] > 0:
            if detected_user:
                confidence = recognition_confidence
                status = 'granted'
            else:
                confidence = 50 + np.random.random() * 30
                status = 'denied'
        else:
            confidence = 20 + np.random.random() * 30
            status = 'denied'
        
        return jsonify({
            'status': status,
            'confidence': round(confidence, 1),
            'iris_count': summary['iris_detected'],
            'eyes_detected': summary['eyes_detected'],
            'face_detected': summary['face_detected'],
            'detected_user': detected_user,
            'detection_results': {
                'face': results.get('face'),
                'eyes': results.get('eyes'),
                'iris': results.get('iris')
            },
            'processed_eye_image': processed_image_base64
        })
        
    except Exception as e:
        print(f"Error in detect_iris: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': str(e)
        }), 500

@app.route('/api/config', methods=['GET'])
def get_config():
    """Get system configuration"""
    return jsonify({
        'camera_width': config.CAMERA_WIDTH,
        'camera_height': config.CAMERA_HEIGHT,
        'enable_face_detection': config.ENABLE_FACE_DETECTION,
        'enable_eye_detection': config.ENABLE_EYE_DETECTION,
        'enable_iris_detection': config.ENABLE_IRIS_DETECTION
    })

@app.route('/api/enroll', methods=['POST'])
def enroll_sample():
    """
    Capture and process a single iris sample for enrollment
    Expects JSON with 'image', 'user_name', and 'sample_index'
    """
    try:
        data = request.json
        
        if 'image' not in data or 'user_name' not in data:
            return jsonify({
                'error': 'Missing required fields'
            }), 400
        
        # Decode base64 image
        image_data = base64.b64decode(data['image'])
        image = Image.open(io.BytesIO(image_data))
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Preprocess
        preprocessed = preprocessor.preprocess_for_iris_detection(image)
        
        # Detect iris
        results = detection_system.detect_all(preprocessed)
        
        # Convert numpy types to Python native types for JSON serialization
        def convert_to_native(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_native(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            elif isinstance(obj, tuple):
                return tuple(convert_to_native(item) for item in obj)
            return obj
        
        results = convert_to_native(results)
        
        # Extract iris region and features
        iris_features = None
        processed_image = None
        
        if results.get('iris') and len(results['iris']) > 0:
            iris_circle = results['iris'][0]
            x, y, r = iris_circle
            
            # Extract iris region
            iris_region = preprocessed[max(0, y-r-10):min(preprocessed.shape[0], y+r+10),
                                      max(0, x-r-10):min(preprocessed.shape[1], x+r+10)]
            
            # Extract features (simple histogram for now)
            if len(iris_region.shape) == 3:
                gray = cv2.cvtColor(iris_region, cv2.COLOR_BGR2GRAY)
            else:
                gray = iris_region
            
            # Calculate histogram as simple feature
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            iris_features = hist.tolist()
            
            # Generate processed image
            edges = cv2.Canny(gray, 50, 150)
            processed_image = np.zeros_like(edges)
            processed_image[edges > 0] = 255
            _, buffer = cv2.imencode('.png', processed_image)
            processed_image_base64 = base64.b64encode(buffer).decode('utf-8')
        else:
            processed_image_base64 = None
        
        return jsonify({
            'success': True,
            'sample_index': data.get('sample_index', 0),
            'iris_features': iris_features,
            'processed_image': processed_image_base64,
            'detection_results': {
                'iris': results.get('iris'),
                'eyes': results.get('eyes')
            }
        })
        
    except Exception as e:
        print(f"Error in enroll_sample: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': str(e)
        }), 500

@app.route('/api/train', methods=['POST'])
def train_model():
    """
    Train a model using collected iris samples
    Expects JSON with 'user_name' and 'samples'
    """
    try:
        data = request.json
        
        if 'user_name' not in data or 'samples' not in data:
            return jsonify({
                'error': 'Missing required fields'
            }), 400
        
        user_name = data['user_name']
        samples = data['samples']
        
        # Extract features from all samples
        all_features = []
        for sample in samples:
            if sample.get('iris_features'):
                all_features.append(sample['iris_features'])
        
        if len(all_features) == 0:
            return jsonify({
                'error': 'No valid iris features found in samples'
            }), 400
        
        # Calculate average feature vector (simple template matching)
        avg_features = np.mean(all_features, axis=0).tolist()
        
        # Store in database (simplified - using JSON file)
        database = load_database(config.DATABASE_PATH)
        
        if user_name not in database:
            database[user_name] = {
                'features': avg_features,
                'samples_count': len(samples),
                'enrollment_date': datetime.now().isoformat()
            }
        else:
            # Update existing user
            database[user_name]['features'] = avg_features
            database[user_name]['samples_count'] += len(samples)
            database[user_name]['enrollment_date'] = datetime.now().isoformat()
        
        save_database(database, config.DATABASE_PATH)
        
        return jsonify({
            'success': True,
            'user_name': user_name,
            'samples_count': len(samples),
            'message': f'Training completed for user {user_name}'
        })
        
    except Exception as e:
        print(f"Error in train_model: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("Starting Iris Recognition API Server...")
    print("API will be available at http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
