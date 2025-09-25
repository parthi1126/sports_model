import mediapipe as mp
import cv2
import numpy as np
import tensorflow as tf
import time
import math

class VerticalJumpAssessment:
    def __init__(self):
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose
        self.model = tf.keras.models.load_model('vertical_jump_model.keras')
        
        self.phase = "height"
        self.start_time = time.time()
        self.height_measurements = []
        self.weight_measurements = []
        self.estimated_height = 0
        self.estimated_weight = 0
        self.body_mass = 0
        self.age = 0
        self.gender = ""
        
        self.get_user_inputs()
        
        self.strength_categories = {
            "world_class_male": {"excellent": 81.3, "above_avg": 71.0, "average": 60.9, "below_avg": 50.8},
            "world_class_female": {"excellent": 71.1, "above_avg": 60.9, "average": 50.8, "below_avg": 40.6},
            "16_19_male": {"excellent": 65, "above_avg": 50, "average": 40, "below_avg": 30},
            "16_19_female": {"excellent": 58, "above_avg": 47, "average": 36, "below_avg": 26},
            "15_16_male": {"excellent": 65, "above_avg": 56, "average": 50, "below_avg": 40},
            "15_16_female": {"excellent": 60, "above_avg": 51, "average": 41, "below_avg": 35},
            "20_plus_male": {"excellent": 70, "above_avg": 56, "average": 41, "below_avg": 31},
            "20_plus_female": {"excellent": 60, "above_avg": 46, "average": 31, "below_avg": 21}
        }
    
    def get_user_inputs(self):
        print("=== Vertical Jump Assessment Setup ===")
        while True:
            try:
                self.body_mass = float(input("Enter your body mass (kg): "))
                if self.body_mass > 0:
                    break
                print("Please enter a positive value.")
            except ValueError:
                print("Please enter a valid number.")
        
        while True:
            try:
                self.age = int(input("Enter your age (years): "))
                if self.age > 0:
                    break
                print("Please enter a positive value.")
            except ValueError:
                print("Please enter a valid number.")
        
        while True:
            gender_input = input("Enter your gender (male/female): ").lower().strip()
            if gender_input in ['male', 'female']:
                self.gender = gender_input
                break
            print("Please enter 'male' or 'female'.")
    
    def extract_keypoints_for_cnn(self, results):
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            
            # Extract only the 10 joints used in CNN training
            joint_indices = [0, 23, 24, 25, 26, 27, 28, 11, 11, 12]  # MediaPipe indices
            
            keypoints = []
            for idx in joint_indices:
                landmark = landmarks[idx]
                keypoints.extend([landmark.x, landmark.y, landmark.z])
            
            return np.array(keypoints).reshape(1, 30)  # 10 joints × 3 coordinates = 30 features
        return None
    
    def estimate_height_from_pose(self, results, image_shape):
        if not results.pose_landmarks:
            return 0
        
        h, w = image_shape
        landmarks = results.pose_landmarks.landmark
        
        if (landmarks[0].visibility < 0.5 or landmarks[27].visibility < 0.5 or 
            landmarks[28].visibility < 0.5 or landmarks[11].visibility < 0.5 or landmarks[12].visibility < 0.5):
            return 0
        
        nose = landmarks[0]
        left_ankle = landmarks[27]
        right_ankle = landmarks[28]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        
        top_y = nose.y * h
        bottom_y = max(left_ankle.y, right_ankle.y) * h
        pixel_height = abs(bottom_y - top_y)
        
        shoulder_width_px = abs(left_shoulder.x - right_shoulder.x) * w
        
        if shoulder_width_px > 20:
            scale_factor = 40 / shoulder_width_px
            estimated_height = pixel_height * scale_factor
            return max(120, min(220, estimated_height))
        
        return 0
    
    def estimate_weight_from_pose(self, results, height_cm):
        if not results.pose_landmarks or height_cm == 0:
            return 0
        
        landmarks = results.pose_landmarks.landmark
        
        if (landmarks[11].visibility < 0.5 or landmarks[12].visibility < 0.5 or 
            landmarks[23].visibility < 0.5 or landmarks[24].visibility < 0.5):
            return 0
        
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        
        shoulder_width = abs(left_shoulder.x - right_shoulder.x)
        hip_width = abs(left_hip.x - right_hip.x)
        torso_height = abs((left_shoulder.y + right_shoulder.y)/2 - (left_hip.y + right_hip.y)/2)
        
        if shoulder_width > 0 and hip_width > 0 and torso_height > 0:
            body_volume_factor = (shoulder_width + hip_width) * torso_height
            estimated_bmi = 18.5 + (body_volume_factor * 25)
            estimated_weight = estimated_bmi * (height_cm/100)**2
            return max(40, min(150, estimated_weight))
        
        return 0
    
    def predict_vertical_jump(self, keypoints):
        if keypoints is None:
            return 0
        
        try:
            if keypoints.shape[1] == 30:
                keypoints_lstm = keypoints.reshape(1, 1, 30)
                prediction = self.model.predict(keypoints_lstm, verbose=0)
                result_meters = abs(float(prediction[0][0]))
                result_cm = result_meters * 100  # Convert to centimeters
                
                # If prediction is very small (< 5cm), consider it as no jump
                if result_cm < 5:
                    return 0
                
                return result_cm
            
            return 0
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return 0
    
    def get_strength_category(self, jump_height_cm):
        if self.age >= 20:
            category_key = f"20_plus_{self.gender}"
        elif 16 <= self.age <= 19:
            category_key = f"16_19_{self.gender}"
        elif 15 <= self.age <= 16:
            category_key = f"15_16_{self.gender}"
        else:
            category_key = f"16_19_{self.gender}"
        
        if category_key not in self.strength_categories:
            return "Unknown"
        
        thresholds = self.strength_categories[category_key]
        
        if jump_height_cm >= thresholds["excellent"]:
            return "Excellent"
        elif jump_height_cm >= thresholds["above_avg"]:
            return "Above Average"
        elif jump_height_cm >= thresholds["average"]:
            return "Average"
        elif jump_height_cm >= thresholds["below_avg"]:
            return "Below Average"
        else:
            return "Poor"
    
    def calculate_average_power(self, jump_height_cm):
        if jump_height_cm <= 0:
            return 0
        
        jump_height_m = jump_height_cm / 100
        power = math.sqrt(4.9) * self.body_mass * math.sqrt(jump_height_m) * 9.81
        return power
    
    def draw_height_reference_line(self, image, results):
        if not results.pose_landmarks:
            return
        
        h, w = image.shape[:2]
        landmarks = results.pose_landmarks.landmark
        
        if (landmarks[0].visibility > 0.5 and landmarks[27].visibility > 0.5 and 
            landmarks[28].visibility > 0.5 and landmarks[12].visibility > 0.5):
            
            nose = landmarks[0]
            left_ankle = landmarks[27]
            right_ankle = landmarks[28]
            right_shoulder = landmarks[12]
            
            top_y = int(nose.y * h)
            bottom_y = int(max(left_ankle.y, right_ankle.y) * h)
            right_x = int(right_shoulder.x * w + 60)
            
            cv2.line(image, (right_x, top_y), (right_x, bottom_y), (0, 255, 0), 4)
            cv2.circle(image, (right_x, top_y), 6, (0, 255, 0), -1)
            cv2.circle(image, (right_x, bottom_y), 6, (0, 255, 0), -1)
            
            mid_y = (top_y + bottom_y) // 2
            if hasattr(self, 'estimated_height') and self.estimated_height > 0:
                cv2.putText(image, f"{self.estimated_height:.0f}cm", (right_x + 15, mid_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    def run(self):
        camera_found = False
        for camera_index in [0, 1, 2, 3]:
            cap = cv2.VideoCapture(camera_index)
            if cap.isOpened():
                print(f"Camera found at index {camera_index}")
                camera_found = True
                break
            cap.release()
        
        if not camera_found:
            print("No camera found. Please check your camera connection.")
            return
        
        print("Starting assessment...")
        print("Phase 1: Height estimation (10 seconds)")
        
        with self.mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            while cap.isOpened():
                ret, image = cap.read()
                if not ret:
                    break
                
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image_rgb.flags.writeable = False
                results = pose.process(image_rgb)
                image_rgb.flags.writeable = True
                image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
                
                h, w = image.shape[:2]
                current_time = time.time()
                elapsed_time = current_time - self.start_time
                
                if self.phase == "height" and elapsed_time < 10:
                    height = self.estimate_height_from_pose(results, (h, w))
                    if height > 0:
                        self.height_measurements.append(height)
                    
                    countdown = 10 - int(elapsed_time)
                    cv2.rectangle(image, (10, 10), (600, 100), (0, 0, 0), -1)
                    cv2.putText(image, f"HEIGHT ESTIMATION: {countdown}s", (20, 40), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    if self.height_measurements:
                        avg_height = np.mean(self.height_measurements)
                        cv2.putText(image, f"Current: {avg_height:.1f} cm", (20, 70), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    else:
                        cv2.putText(image, "Stand still, show full body", (20, 70), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                
                elif self.phase == "height" and elapsed_time >= 10:
                    if self.height_measurements:
                        self.estimated_height = np.mean(self.height_measurements)
                    else:
                        self.estimated_height = 170
                    self.phase = "weight"
                    self.start_time = current_time
                    print(f"Phase 2: Weight estimation (10 seconds) - Height: {self.estimated_height:.1f}cm")
                
                elif self.phase == "weight" and elapsed_time < 10:
                    weight = self.estimate_weight_from_pose(results, self.estimated_height)
                    if weight > 0:
                        self.weight_measurements.append(weight)
                    
                    countdown = 10 - int(elapsed_time)
                    cv2.rectangle(image, (10, 10), (600, 120), (0, 0, 0), -1)
                    cv2.putText(image, f"WEIGHT ESTIMATION: {countdown}s", (20, 40), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.putText(image, f"Height: {self.estimated_height:.1f} cm", (20, 70), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    if self.weight_measurements:
                        avg_weight = np.mean(self.weight_measurements)
                        cv2.putText(image, f"Current Weight: {avg_weight:.1f} kg", (20, 100), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    else:
                        cv2.putText(image, "Stand still for weight estimation", (20, 100), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                
                elif self.phase == "weight" and elapsed_time >= 10:
                    if self.weight_measurements:
                        self.estimated_weight = np.mean(self.weight_measurements)
                    else:
                        self.estimated_weight = 65
                    self.phase = "jump"
                    print(f"Phase 3: Vertical jump assessment - Weight: {self.estimated_weight:.1f}kg")
                
                elif self.phase == "jump":
                    keypoints = self.extract_keypoints_for_cnn(results)
                    jump_height = self.predict_vertical_jump(keypoints)
                    
                    strength_rating = self.get_strength_category(jump_height)
                    power = self.calculate_average_power(jump_height)
                    
                    cv2.rectangle(image, (10, 10), (500, 200), (0, 0, 0), -1)
                    cv2.putText(image, "VERTICAL JUMP ASSESSMENT", (20, 35), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    cv2.putText(image, f"Height: {self.estimated_height:.1f} cm", (20, 60), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.putText(image, f"Weight: {self.estimated_weight:.1f} kg", (20, 80), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.putText(image, f"Jump Height: {jump_height:.1f} cm", (20, 105), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(image, f"Rating: {strength_rating}", (20, 130), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    cv2.putText(image, f"Power: {power:.1f} Watts", (20, 155), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                    cv2.putText(image, "Press 'q' to quit", (20, 180), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)
                
                # Draw skeleton
                if results.pose_landmarks:
                    self.mp_drawing.draw_landmarks(image, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
                
                # Draw height reference line
                self.draw_height_reference_line(image, results)
                
                cv2.imshow("Vertical Jump Assessment", image)
                
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break
        
        cap.release()
        cv2.destroyAllWindows()
        print("Assessment completed successfully")

if __name__ == "__main__":
    assessment = VerticalJumpAssessment()
    assessment.run()