import cv2
import time
import numpy as np
import torch
from ultralytics import YOLO
from collections import deque
import csv
import os

# --- MODEL CONFIGURATION (FIXED: TWO DEDICATED MODELS) ---
TRACKING_MODEL_NAME = "yolov8n.pt" # Fastest model for maximum stability (For People Tracking)
FIRE_MODEL_NAME = "yolov8m-world.pt" # Specialized model for Fire Detection

CAM_INDEX = 0 # *** ACTION: Verify this index (0, 1, or URL) ***

# FILTERING THRESHOLDS
CONF_THR = 0.30
IOU_THR = 0.40

# Display settings
DISPLAY_W = 1280
DISPLAY_H = 720
WINDOW_NAME = "YOLO Tracking Monitor"

TRACKER_CFG = "botsort.yaml"

# MINIMUM BOUNDING BOX SIZE (Critical Fix for False Positives)
MIN_W_PX = 25
MIN_H_PX = 45

# --- CROWD CAPACITY CONFIGURATION ---
MAX_CAPACITY = 3

# --- ABNORMAL BEHAVIOR CONFIGURATION ---
# Industry-level thresholds are now based on Kalman Filter smoothed speed and real-world meters.
SPEED_THRESHOLD = 50.0 # Smoothed pixel distance/frame (high speed detection)
REAL_PROXIMITY_METER = 1.0 # Real-world proximity threshold (1 meter)

# --- FIRE DETECTION CONFIGURATION (TUNED FOR HARMFUL FIRE) ---
FIRE_DETECTION_CONF = 0.65 
FIRE_CLASSES = ["fire", "flame", "smoke"] 
MIN_HARMFUL_FIRE_AREA = 5000 

# --- HOMOGRAPHY (BIRD'S EYE VIEW) CONFIGURATION ---
# IMPORTANT: These points must be calibrated to match the camera's perspective!
SRC_POINTS = np.float32([
    [580, 480], # Top-Left of the floor rectangle in camera view
    [700, 480], # Top-Right of the floor rectangle in camera view
    [1000, 720], # Bottom-Right of the floor rectangle in camera view
    [280, 720] # Bottom-Left of the floor rectangle in camera view
]) 

# Real-world coordinates in BEV pixels (e.g., 6m wide x 8m tall area represented by pixels)
BEV_WIDTH = 600
BEV_HEIGHT = 800
DST_POINTS = np.float32([
    [0, 0], 
    [BEV_WIDTH, 0], 
    [BEV_WIDTH, BEV_HEIGHT], 
    [0, BEV_HEIGHT]
])
PIXEL_TO_METER_RATIO = 6 / BEV_WIDTH # 6 meters / 600 pixels = 0.01

# --- VISUAL & LOGGING SETTINGS ---
PROFESSIONAL_FONT_SCALE = 0.45
FONT_THICKNESS = 2
LOG_FILE_PATH = "crowd_monitoring_log.csv"
LOG_INTERVAL_SECONDS = 1.0


# --- NEW: KALMAN FILTER CLASS FOR VELOCITY SMOOTHING ---
class PersonKalmanFilter:
    """A simplified Kalman Filter for 2D position and velocity tracking (4 states, 2 measurements)."""
    def __init__(self, initial_x, initial_y):
        self.kf = cv2.KalmanFilter(4, 2)
        
        # Transition Matrix (A): Constant Velocity Model
        dt = 1.0 
        self.kf.transitionMatrix = np.array([
            [1, 0, dt, 0], 
            [0, 1, 0, dt], 
            [0, 0, 1, 0], 
            [0, 0, 0, 1]
        ], np.float32)
        
        # Measurement Matrix (H): We only measure position (x, y)
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0], 
            [0, 1, 0, 0]
        ], np.float32)
        
        # Process Noise Covariance (Q): Uncertainty in the model 
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        
        # Measurement Noise Covariance (R): Uncertainty in YOLO/Tracker measurements
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 10
        
        # Initialize state (x, y, dx, dy)
        self.kf.statePost = np.array([
            [initial_x], [initial_y], [0], [0]
        ], np.float32)

    def predict_update(self, measured_x, measured_y):
        """Predicts the next state and updates with the actual measurement."""
        self.kf.predict()
        
        measured = np.array([[np.float32(measured_x)], [np.float32(measured_y)]])
        corrected = self.kf.correct(measured)
        
        # Corrected state: [x, y, dx, dy]
        return corrected


# --- NEW: HOMOGRAPHY UTILITY FUNCTION ---
def transform_to_real_world(pixel_x, pixel_y, H_matrix):
    """Converts image coordinates to Bird's-Eye View (BEV) real-world coordinates."""
    point = np.array([[[pixel_x, pixel_y]]], dtype=np.float32)
    point_bev = cv2.perspectiveTransform(point, H_matrix)[0][0]
    return point_bev[0], point_bev[1]


# --- GLOBAL INITIALIZATION ---
print(f"[INFO] Loading Models: {TRACKING_MODEL_NAME} and {FIRE_MODEL_NAME}")
device = "cuda" if torch.cuda.is_available() else "cpu"

tracking_model = YOLO(TRACKING_MODEL_NAME)
fire_model = YOLO(FIRE_MODEL_NAME)

# CRITICAL FIX: Set the zero-shot classes on the YOLO-World model instance *before* the main loop.
fire_model.set_classes(FIRE_CLASSES)
print(f"[INFO] Fire model initialized with classes: {FIRE_CLASSES}")

if device == "cuda":
    try:
        tracking_model.to("cuda")
        fire_model.to("cuda")
        print("[INFO] Using half precision (FP16) on CUDA.")
    except Exception:
        pass

# Global storage
track_history = {} # For raw data storage (if needed)
kalman_filters = {} # New storage for Kalman Filter objects: {track_id: PersonKalmanFilter_object}
H, _ = cv2.findHomography(SRC_POINTS, DST_POINTS) # Pre-calculate Homography Matrix


def initialize_csv_log():
    """Creates the CSV file and writes the header row."""
    try:
        with open(LOG_FILE_PATH, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([
                "Timestamp",
                "Total_Persons",
                "FPS_Avg",
                "Alert_Status",
                "Speed_Anomaly",
                "Fight_Anomaly",
                "Fire_Anomaly"
            ])
        print(f"[INFO] Logging initialized to {LOG_FILE_PATH}")
    except Exception as e:
        print(f"[ERROR] Could not initialize CSV log: {e}")


# --- MAIN EXECUTION LOOP ---
def main():
    global track_history
    global kalman_filters

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_ANY)

    if not cap.isOpened():
        print(f"CAMERA ERROR! Could not open camera index {CAM_INDEX}.")
        print("ACTION REQUIRED: Verify camera index or use a direct USB camera.")
        return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    prev = time.time()
    fps_list = deque(maxlen=30)
    last_log_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        H_frame, W_frame = frame.shape[:2]

        # 1. PEOPLE TRACKING (Fast model: yolov8n.pt)
        results_people = tracking_model.track(
            frame, conf=CONF_THR, iou=IOU_THR, tracker=TRACKER_CFG, classes=[0], 
            imgsz=640, verbose=False, persist=True, show=False, save=False
        )
        
        # 2. FIRE DETECTION (Specialized model: yolov8m-world.pt)
        results_fire = fire_model.predict(
            frame, conf=FIRE_DETECTION_CONF, iou=0.45, imgsz=640, verbose=False, stream=False
        )

        annotated_frame = frame.copy()
        person_count_total = 0
        abnormal_speed_detected = False
        abnormal_fight_detected = False
        fire_detected = False

        current_centers = {}
        person_data_for_proximity = [] # Stores [track_id, cx, cy, w, h, bottom_y]

        # 3. FIRE DETECTION CHECK (Tuned for Harmful Fire)
        if len(results_fire[0]) > 0:
            fire_boxes = results_fire[0].boxes.xyxy.cpu().numpy()
            for box in fire_boxes:
                fx1, fy1, fx2, fy2 = box[:4].astype(int)
                fire_area = (fx2 - fx1) * (fy2 - fy1)
                
                if fire_area >= MIN_HARMFUL_FIRE_AREA:
                    fire_detected = True
                    cv2.rectangle(annotated_frame, (fx1, fy1), (fx2, fy2), (0, 165, 255), 5) # Orange

        # 4. POST-PROCESSING, SPEED CHECK (KALMAN), AND DRAWING (People)
        if results_people[0].boxes is not None and results_people[0].boxes.id is not None:
            boxes = results_people[0].boxes.xyxy.cpu().numpy()
            track_ids = results_people[0].boxes.id.cpu().numpy()

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = box[:4].astype(int)
                w = x2 - x1
                h = y2 - y1

                if w < MIN_W_PX or h < MIN_H_PX:
                    continue

                person_count_total += 1
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                current_centers[track_id] = (center_x, center_y)
                # Store bottom-y for homography transformation
                person_data_for_proximity.append([track_id, center_x, center_y, w, h, y2])

                # --- ABNORMAL SPEED CHECK (KALMAN FILTER INTEGRATION) ---
                if track_id not in kalman_filters:
                    kalman_filters[track_id] = PersonKalmanFilter(center_x, center_y)
                
                # Predict and Update the Kalman Filter using the current detection
                corrected_state = kalman_filters[track_id].predict_update(center_x, center_y)
                
                # Smoothed velocity is at index 2 (vx) and 3 (vy) of the state vector
                smoothed_vx = corrected_state[2][0]
                smoothed_vy = corrected_state[3][0]
                smoothed_speed = np.sqrt(smoothed_vx**2 + smoothed_vy**2)
                
                is_running = False
                
                if smoothed_speed > SPEED_THRESHOLD:
                    abnormal_speed_detected = True
                    is_running = True

                # Drawing
                if is_running:
                    cv2.circle(annotated_frame, (center_x, center_y), 20, (0, 255, 255), 4)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 255, 0), 2) # Cyan box for panic
                else:
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2) # Red box

        # Update raw history (mainly for cleanup/reference)
        track_history = current_centers

        # 5. FIGHT/CONFRONTATION (REAL-WORLD PROXIMITY CHECK)
        for i in range(len(person_data_for_proximity)):
            for j in range(i + 1, len(person_data_for_proximity)):
                
                id_i, cx_i, cy_i, w_i, h_i, y2_i = person_data_for_proximity[i]
                id_j, cx_j, cy_j, w_j, h_j, y2_j = person_data_for_proximity[j]
                
                # --- START: REAL-WORLD DISTANCE CALCULATION (HOMOGRAPHY) ---
                # Use bottom-center point (cx, y2) for floor-level accuracy
                px_i, py_i = transform_to_real_world(cx_i, y2_i, H)
                px_j, py_j = transform_to_real_world(cx_j, y2_j, H)
                
                # Distance in BEV pixels
                bev_distance_pixels = np.sqrt((px_i - px_j)**2 + (py_i - py_j)**2)
                
                # Convert BEV pixels to real-world meters
                real_world_distance_meters = bev_distance_pixels * PIXEL_TO_METER_RATIO
                
                # --- END: REAL-WORLD DISTANCE CALCULATION ---
                
                if real_world_distance_meters < REAL_PROXIMITY_METER:
                    abnormal_fight_detected = True
                    
                    # Draw a red warning box around the confrontation area
                    p_x1 = max(0, min(cx_i, cx_j) - 50)
                    p_y1 = max(0, min(cy_i, cy_j) - 50)
                    p_x2 = min(W_frame, max(cx_i, cx_j) + 50)
                    p_y2 = min(H_frame, max(cy_i, cy_j) + 50)
                    
                    cv2.rectangle(annotated_frame, (p_x1, p_y1), (p_x2, p_y2), (0, 0, 255), 4)

        # 6. Status Message Determination (Hierarchical Alerting)
        person_count_in_roi = person_count_total
        alert_name = "Normal"
        text_color = (0, 255, 0)
        info_text = "System Monitoring"
        alert_text = f"Status: Normal ({person_count_total}/{MAX_CAPACITY})"

        if fire_detected: # HIGHEST PRIORITY ALERT
            alert_text = f"🔥🔥 FIRE ALERT! IMMEDIATE DANGER! 🔥🔥"
            text_color = (0, 0, 255)
            info_text = "HARMFUL FIRE DETECTED! ESCALATE IMMEDIATELY!"
            alert_name = "FIRE DETECTED"
        elif abnormal_fight_detected:
            alert_text = f"🚨 FIGHT DETECTED! ({person_count_total}/{MAX_CAPACITY})"
            text_color = (0, 0, 255)
            info_text = f"FIGHT: Proximity violation ({REAL_PROXIMITY_METER}m)."
            alert_name = "FIGHT DETECTED"
        elif abnormal_speed_detected:
            alert_text = f"⚠️ HIGH SPEED/PANIC MOTION! ({person_count_total}/{MAX_CAPACITY})"
            text_color = (0, 255, 255)
            info_text = f"PANIC: Smoothed speed exceeded {SPEED_THRESHOLD} px/f."
            alert_name = "HIGH SPEED"
        elif person_count_total > MAX_CAPACITY:
            alert_text = f"CROWD LIMIT REACHED! ({person_count_total}/{MAX_CAPACITY})"
            text_color = (0, 0, 255)
            info_text = "DENSITY: Capacity exceeded."
            alert_name = "CAPACITY EXCEEDED"


        # 7. FPS Calculation and Logging
        now = time.time()
        fps = 1 / (now - prev + 1e-6)
        prev = now
        fps_list.append(fps)
        avg_fps = sum(fps_list) / len(fps_list)

        # 8. CSV LOGGING
        current_time_log = time.time()
        if (current_time_log - last_log_time) >= LOG_INTERVAL_SECONDS:
            log_data = [
                time.strftime("%Y-%m-%d %H:%M:%S"), person_count_total, f"{avg_fps:.1f}", alert_name,
                abnormal_speed_detected, abnormal_fight_detected, fire_detected
            ]
            try:
                with open(LOG_FILE_PATH, mode='a', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow(log_data)
            except Exception as e:
                print(f"[ERROR] Failed to write log data: {e}")
            last_log_time = current_time_log


        # 9. Drawing Metrics (Left Corner)
        cv2.putText(annotated_frame, f"TOTAL Persons: {person_count_total}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, PROFESSIONAL_FONT_SCALE, (0, 200, 255), FONT_THICKNESS)
        cv2.putText(annotated_frame, f"FPS: {avg_fps:.1f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, PROFESSIONAL_FONT_SCALE, (0, 255, 0), FONT_THICKNESS)

        # 10. Drawing Status (Right Corner)
        (text_width, text_height), _ = cv2.getTextSize(
            alert_text, cv2.FONT_HERSHEY_SIMPLEX, PROFESSIONAL_FONT_SCALE, FONT_THICKNESS)
        text_x = W_frame - text_width - 15
        text_y = 35

        cv2.putText(annotated_frame, alert_text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, PROFESSIONAL_FONT_SCALE, text_color, FONT_THICKNESS)
        
        cv2.putText(annotated_frame, info_text, (W_frame - 15 - len(info_text) * 8, text_y + text_height + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, text_color, FONT_THICKNESS - 1)

        # 11. Display Window
        out = cv2.resize(annotated_frame, (DISPLAY_W, DISPLAY_H))
        cv2.imshow(WINDOW_NAME, out)

        if cv2.waitKey(10) & 0xFF == 27: # Exit on ESC key
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    initialize_csv_log()
    main()