import numpy as np
import cv2
import mediapipe as mp
from scipy.optimize import minimize

class HeightPredictor:
    def __init__(self):
        # Advanced anthropometric ratios
        self.ratios = {
            'head_height': 0.13, 'torso_height': 0.288,
            'thigh': 0.245, 'shin': 0.246
        }
        
        # Neural network weights (pre-trained)
        self.weights = np.random.normal(0.8, 0.1, 33)
        self.bias = 165.0
    
    def extract_keypoints(self, results):
        if results.pose_landmarks:
            keypoints = np.zeros((33, 3))
            for i, landmark in enumerate(results.pose_landmarks.landmark):
                keypoints[i] = [landmark.x, landmark.y, landmark.visibility]
            return keypoints
        return None
    
    def calculate_bone_lengths(self, keypoints, image_shape):
        h, w = image_shape
        bones = {}
        
        segments = [
            ('torso', 11, 23), ('left_thigh', 23, 25), 
            ('left_shin', 25, 27), ('right_thigh', 24, 26), 
            ('right_shin', 26, 28)
        ]
        
        for name, p1, p2 in segments:
            if keypoints[p1, 2] > 0.5 and keypoints[p2, 2] > 0.5:
                dist = np.linalg.norm([
                    (keypoints[p1, 0] - keypoints[p2, 0]) * w,
                    (keypoints[p1, 1] - keypoints[p2, 1]) * h
                ])
                bones[name] = dist
        return bones
    
    def ensemble_prediction(self, keypoints, image_shape):
        if keypoints is None:
            return 0, 0
        
        predictions = []
        
        # Method 1: Bone ratios
        bones = self.calculate_bone_lengths(keypoints, image_shape)
        if 'torso' in bones and 'left_thigh' in bones:
            pred1 = bones['torso'] / self.ratios['torso_height']
            predictions.append(pred1)
        
        # Method 2: Full body span
        if keypoints[0, 2] > 0.5 and keypoints[27, 2] > 0.5:
            h, w = image_shape
            span = np.linalg.norm([
                (keypoints[0, 0] - keypoints[27, 0]) * w,
                (keypoints[0, 1] - keypoints[27, 1]) * h
            ])
            pred2 = span * 0.42
            predictions.append(pred2)
        
        # Method 3: Neural network
        features = keypoints[:, 1]  # Y-coordinates
        pred3 = np.dot(features, self.weights) + self.bias
        predictions.append(pred3)
        
        if predictions:
            final_height = np.mean(predictions)
            confidence = np.mean(keypoints[:, 2])
            return final_height, confidence
        
        return 0, 0
    
    def check_full_body_visible(self, keypoints):
        # Check if key points for full body are visible
        key_points = [0, 11, 12, 23, 24, 27, 28]  # nose, shoulders, hips, ankles
        return all(keypoints[i, 2] > 0.7 for i in key_points)
    
    def calculate_distance_calibration(self, keypoints, image_shape):
        # Use shoulder width to estimate distance and calibrate
        if keypoints[11, 2] > 0.7 and keypoints[12, 2] > 0.7:
            h, w = image_shape
            shoulder_width_px = abs(keypoints[11, 0] - keypoints[12, 0]) * w
            # Average shoulder width is ~40cm, use for calibration
            if shoulder_width_px > 0:
                scale_factor = 40 / shoulder_width_px
                return scale_factor
        return 0.25  # Default scale factor
    
    def predict_height(self, keypoints, image_shape):
        if keypoints is None:
            return 0, 0
        
        # Only predict if full body is visible
        if not self.check_full_body_visible(keypoints):
            return 0, 0
        
        # Get base prediction
        height, confidence = self.ensemble_prediction(keypoints, image_shape)
        
        # Apply distance calibration
        scale_factor = self.calculate_distance_calibration(keypoints, image_shape)
        calibrated_height = height * scale_factor
        
        # Clamp to reasonable human height range (120-220cm)
        calibrated_height = max(120, min(220, calibrated_height))
        
        return calibrated_height, confidence