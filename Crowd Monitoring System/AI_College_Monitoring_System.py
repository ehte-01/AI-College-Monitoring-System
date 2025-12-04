import cv2
import time
import numpy as np
import torch
from ultralytics import YOLO
from collections import deque
import csv
import os
import asyncio
import websockets
import json
import base64

# --- MODEL CONFIGURATION (THREE DEDICATED MODELS) ---
TRACKING_MODEL_NAME = "yolov8n.pt"  
SAFETY_MODEL_NAME = "yolov8m-world.pt"
POSE_MODEL_NAME = "yolov8n-pose.pt"

# --- CAMERA CONFIGURATION ---
CAM_INDEX = 0  # Primary classroom camera (your mobile)
CORRIDOR_CAM_INDEX = 1  # Corridor camera (second mobile/device via WiFi - default)
CLASSROOM_2_CAM_INDEX = 2  # Classroom 2 camera (third mobile/device via WiFi)

# Camera source configuration
# For IP cameras on WiFi, use: "rtsp://username:password@ip_address:port/stream"
# For Iriun Webcam: use camera index (0, 1, 2, etc.)
# For mobile cameras via Iriun on same WiFi:
#   1. Install Iriun Webcam app on mobile device
#   2. Connect mobile to same WiFi network
#   3. Start Iriun server on mobile
#   4. Each mobile camera will appear as a separate camera index (0, 1, 2, etc.)
#   5. Add them to CAMERA_SOURCES with unique names
#
# Example configuration:
# CAMERA_SOURCES = {
#     "classroom_1": 0,  # Iriun camera index (first mobile/device)
#     "corridor_a": 1,  # Iriun camera index (second mobile/device)
#     "classroom_2": 2,  # Iriun camera index (third mobile/device)
#     "entrance": "rtsp://admin:password@192.168.1.100:554/stream1",  # IP camera on WiFi
# }
CAMERA_SOURCES = {
    "classroom_1": CAM_INDEX,  # Camera index 0 (your mobile)
    "classroom_2": CLASSROOM_2_CAM_INDEX,  # Camera index 2 (third device)
    "corridor_a": CORRIDOR_CAM_INDEX  # Camera index 1 (second device - default corridor)
}
CURRENT_CAMERA = "classroom_1"  # Active camera source (can be changed via WebSocket)
CORRIDOR_CAMERA_AVAILABLE = True  # Corridor camera is now default 

# FILTERING THRESHOLDS (Simplified - like original working version)
CONF_THR = 0.30  # Original working threshold
IOU_THR = 0.40
MIN_W_PX = 25  # Original working threshold (was working before)
MIN_H_PX = 45  # Original working threshold (was working before)
# Removed complex aspect ratio and area filters - they were filtering out valid people 

# --- BEHAVIORAL AND SAFETY CONFIGURATION ---
MAX_CAPACITY = 75 
SPEED_THRESHOLD = 50.0  
REAL_PROXIMITY_METER = 1.0  
SAFETY_DETECTION_CONF = 0.65

# --- INDUSTRIAL-GRADE FIGHT DETECTION CONFIGURATION ---
# Multi-factor fight detection thresholds
FIGHT_PROXIMITY_THRESHOLD = 0.25  # Normalized distance (stricter than before)
FIGHT_MIN_DURATION_SEC = 2.0  # Must be close for at least 2 seconds
FIGHT_SPEED_THRESHOLD = 30.0  # High speed movement (pixels/frame)
FIGHT_AGGRESSIVE_MOVEMENT_THRESHOLD = 20.0  # Rapid direction changes
FIGHT_POSE_ANALYSIS_ENABLED = True  # Use pose estimation for fight detection
FIGHT_CONFIDENCE_THRESHOLD = 0.7  # Minimum confidence score (0-1) to trigger alert  

# LOITERING & TEACHER PRODUCTIVITY CONFIGURATION
LOITERING_SPEED_THR = 5.0  
LOITERING_TIME_SEC = 15.0  
ACTIVE_TEACHING_ZONE = (400, 50, 880, 200) # x1, y1, x2, y2 coordinates in pixels (assuming 1280x720)
# Teaching zone represents the area near whiteboard/blackboard where teachers stand and teach

# --- TEACHER IDENTIFICATION CONFIGURATION ---
# Teacher Identification Logic - Multi-factor approach
# IMPORTANT: Teacher must be STANDING and in TEACHING ZONE (near whiteboard/blackboard)
TEACHER_MIN_HEIGHT_PX = 120  # Minimum height in pixels for adult (teacher) - adjusted for 720p
STUDENT_MAX_HEIGHT_PX = 200  # Maximum height in pixels for student (varies by camera distance)
TEACHER_MIN_AREA_PX = 30000  # Minimum bounding box area for teacher (larger = adult)
STUDENT_MAX_AREA_PX = 50000  # Maximum bounding box area for student
TEACHER_IDENTIFICATION_THRESHOLD = 0.6  # Minimum confidence score (0-1) to identify as teacher (increased for stricter detection)
# Pose-based standing detection thresholds
TEACHER_STANDING_ASPECT_RATIO_MIN = 1.2  # Height/Width ratio for standing person (must be > 1.2)
TEACHER_POSE_UPRIGHT_THRESHOLD = 0.6  # Minimum confidence that person is standing upright

# ADAPTIVE BEHAVIORAL PROFILING (K-MEANS PLACEHOLDERS)
KMEANS_CENTERS = np.array([[5.0, 0.2, 0.8], [25.0, 0.5, 0.5], [1.0, 0.8, 0.9]])
ANOMALY_DISTANCE_THRESHOLD = 5.0  

# --- ILLNESS AND COLLAPSE DETECTION CONFIGURATION ---
DROWSINESS_TIME_SEC = 10.0
DROWSINESS_Y_DIFF_THR = 40
DROWSINESS_CHECK_INTERVAL = 5
COLLAPSE_DROP_THRESHOLD = 50 
COLLAPSE_CONFIDENCE_DROP = 0.20 

# --- CORRIDOR MONITORING CONFIGURATION ---
# Based on timetable: Classes run Mon-Fri, Lunch break, and periods before/after lunch
# Typical Indian college schedule: 9:00 AM start, 1 hour periods, lunch 1-2 PM
# Adjust these times based on your actual timetable
CLASS_PERIODS = [
    {"start": (9, 0), "end": (10, 0)},   # Period 1: 9:00-10:00
    {"start": (10, 0), "end": (11, 0)},   # Period 2: 10:00-11:00
    {"start": (11, 0), "end": (12, 0)},   # Period 3: 11:00-12:00
    {"start": (12, 0), "end": (13, 0)},   # Period 4: 12:00-1:00 PM
    {"start": (14, 0), "end": (15, 0)},   # Period 5: 2:00-3:00 PM (after lunch)
    {"start": (15, 0), "end": (16, 0)},   # Period 6: 3:00-4:00 PM
    {"start": (16, 0), "end": (17, 0)},   # Period 7: 4:00-5:00 PM
]

BREAK_TIMES = [
    {"start": (13, 0), "end": (14, 0)}    # Lunch break 1:00 PM - 2:00 PM
]

# Corridor roaming grace period after class ends (3-4 minutes)
CORRIDOR_GRACE_PERIOD_MINUTES = 4  # 4 minutes grace period after class ends
MIN_CORRIDOR_PERSONS_FOR_ALERT = 1 

# EXPANDED ZERO-SHOT CLASSES 
SAFETY_BEHAVIOR_CLASSES = [
    "fire", "smoke", "phone use", "sleeping", "unattended bag", 
    "weapon", "hard hat", "goggles"
]  
MIN_HARMFUL_FIRE_AREA = 5000  

# --- HOMOGRAPHY (BIRD'S EYE VIEW) CONFIGURATION ---
SRC_POINTS = np.float32([[100, 150], [1180, 150], [1200, 700], [80, 700]])
BEV_WIDTH = 600; BEV_HEIGHT = 800
DST_POINTS = np.float32([[0, 0], [BEV_WIDTH, 0], [BEV_WIDTH, BEV_HEIGHT], [0, BEV_HEIGHT]])
PIXEL_TO_METER_RATIO = 6 / BEV_WIDTH

# --- LOGGING & TRACKER SETTINGS ---
LOG_FILE_PATH = "college_monitoring_log.csv"; LOG_INTERVAL_SECONDS = 1.0
TRACKER_CFG = "botsort.yaml"

# --- KALMAN FILTER CLASS ---
class PersonKalmanFilter:
    def __init__(self, initial_x, initial_y):
        self.kf = cv2.KalmanFilter(4, 2); dt = 1.0  
        self.kf.transitionMatrix = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 10
        self.kf.statePost = np.array([[initial_x], [initial_y], [0], [0]], np.float32)

    def predict_update(self, measured_x, measured_y):
        self.kf.predict(); measured = np.array([[np.float32(measured_x)], [np.float32(measured_y)]])
        corrected = self.kf.correct(measured); return corrected

# --- HOMOGRAPHY UTILITY FUNCTION ---
def transform_to_real_world(pixel_x, pixel_y, H_matrix):
    point = np.array([[[pixel_x, pixel_y]]], dtype=np.float32)
    point_bev = cv2.perspectiveTransform(point, H_matrix)[0][0]
    return point_bev[0], point_bev[1]

# --- ANOMALY DETECTION FUNCTIONS ---
def calculate_anomaly_score(feature_vector, centers, anomaly_threshold):
    distances = np.linalg.norm(centers - feature_vector, axis=1)
    min_distance = np.min(distances)
    is_anomaly = min_distance > anomaly_threshold
    return is_anomaly, min_distance

def analyze_pose_for_disengagement(keypoints):
    """Analyzes keypoints for slumped or disengaged posture (Intent Recognition)."""
    if keypoints.shape[0] < 17: return False  
    l_shoulder_y = keypoints[5, 1]; r_shoulder_y = keypoints[6, 1]
    l_hip_y = keypoints[11, 1]; r_hip_y = keypoints[12, 1]
    nose_y = keypoints[0, 1]
    
    avg_shoulder_y = (l_shoulder_y + r_shoulder_y) / 2
    avg_hip_y = (l_hip_y + r_hip_y) / 2
    
    is_slumped = (avg_shoulder_y - avg_hip_y) > 0.1 * (avg_hip_y - avg_shoulder_y)
    is_head_down = (nose_y > avg_shoulder_y)  
    return is_slumped and is_head_down

def is_person_standing(keypoints, bbox_height, bbox_width):
    """
    Determines if a person is standing upright (not lying down or sleeping).
    Returns True if person appears to be standing, False otherwise.
    """
    if keypoints is None or len(keypoints) < 17:
        return False  # Cannot determine without pose data
    
    # Check if keypoints are valid (confidence > 0)
    valid_keypoints = keypoints[keypoints[:, 2] > 0]
    if len(valid_keypoints) < 8:  # Need at least 8 keypoints for reliable detection
        return False
    
    # Keypoint indices
    # 5=left_shoulder, 6=right_shoulder, 11=left_hip, 12=right_hip,
    # 13=left_knee, 14=right_knee, 15=left_ankle, 16=right_ankle
    
    # Check aspect ratio: standing person should have height > width
    aspect_ratio = bbox_height / (bbox_width + 1e-6)  # Avoid division by zero
    if aspect_ratio < TEACHER_STANDING_ASPECT_RATIO_MIN:
        return False  # Person is likely lying down (width > height)
    
    # Check vertical alignment: shoulders should be above hips, hips above knees, knees above ankles
    left_shoulder = keypoints[5] if keypoints[5, 2] > 0 else None
    right_shoulder = keypoints[6] if keypoints[6, 2] > 0 else None
    left_hip = keypoints[11] if keypoints[11, 2] > 0 else None
    right_hip = keypoints[12] if keypoints[12, 2] > 0 else None
    left_knee = keypoints[13] if keypoints[13, 2] > 0 else None
    right_knee = keypoints[14] if keypoints[14, 2] > 0 else None
    
    # Need at least shoulders and hips to determine if standing
    if (left_shoulder is None and right_shoulder is None) or (left_hip is None and right_hip is None):
        return False
    
    # Calculate average positions
    shoulder_y = (left_shoulder[1] if left_shoulder is not None else right_shoulder[1])
    if left_shoulder is not None and right_shoulder is not None:
        shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
    
    hip_y = (left_hip[1] if left_hip is not None else right_hip[1])
    if left_hip is not None and right_hip is not None:
        hip_y = (left_hip[1] + right_hip[1]) / 2
    
    # For standing person: shoulders should be above hips
    # If hips are above shoulders, person is likely lying down or in unusual position
    if hip_y < shoulder_y:
        return False  # Person is likely lying down
    
    # Check if person is in a horizontal position (lying down)
    # If shoulders and hips are at similar Y levels, person might be lying
    vertical_separation = abs(shoulder_y - hip_y)
    if vertical_separation < bbox_height * 0.15:  # Less than 15% of bbox height separation
        return False  # Person is likely lying horizontally
    
    return True  # Person appears to be standing upright

# --- TIME CHECK FUNCTIONS ---
def is_break_time():
    """Checks if the current system time falls within any defined break period."""
    current_hour = time.localtime().tm_hour
    current_minute = time.localtime().tm_min
    current_time_minutes = current_hour * 60 + current_minute

    for break_period in BREAK_TIMES:
        start_h, start_m = break_period["start"]
        end_h, end_m = break_period["end"]
        start_time_minutes = start_h * 60 + start_m
        end_time_minutes = end_h * 60 + end_m

        if start_time_minutes <= current_time_minutes < end_time_minutes:
            return True
    return False

def is_class_period():
    """Checks if current time is during a class period."""
    current_hour = time.localtime().tm_hour
    current_minute = time.localtime().tm_min
    current_time_minutes = current_hour * 60 + current_minute

    for period in CLASS_PERIODS:
        start_h, start_m = period["start"]
        end_h, end_m = period["end"]
        start_time_minutes = start_h * 60 + start_m
        end_time_minutes = end_h * 60 + end_m

        if start_time_minutes <= current_time_minutes < end_time_minutes:
            return True
    return False

def get_grace_period_end_time():
    """Returns the end time of grace period after last class period ended."""
    current_hour = time.localtime().tm_hour
    current_minute = time.localtime().tm_min
    current_time_minutes = current_hour * 60 + current_minute
    
    # Find the most recent class period that ended
    last_period_end = None
    for period in CLASS_PERIODS:
        end_h, end_m = period["end"]
        end_time_minutes = end_h * 60 + end_m
        if end_time_minutes < current_time_minutes:
            if last_period_end is None or end_time_minutes > last_period_end:
                last_period_end = end_time_minutes
    
    if last_period_end:
        grace_end = last_period_end + CORRIDOR_GRACE_PERIOD_MINUTES
        return grace_end
    return None

def is_in_grace_period():
    """Checks if current time is within grace period after class ends."""
    current_hour = time.localtime().tm_hour
    current_minute = time.localtime().tm_min
    current_time_minutes = current_hour * 60 + current_minute
    
    grace_end = get_grace_period_end_time()
    if grace_end:
        return current_time_minutes <= grace_end
    return False

# --- GLOBAL INITIALIZATION ---
print(f"[INFO] Loading Models: {TRACKING_MODEL_NAME}, {SAFETY_MODEL_NAME}, {POSE_MODEL_NAME}")
device = "cuda" if torch.cuda.is_available() else "cpu"

# Suppress YOLO model loading messages
try:
    tracking_model = YOLO(TRACKING_MODEL_NAME, verbose=False)
    safety_model = YOLO(SAFETY_MODEL_NAME, verbose=False)
    pose_model = YOLO(POSE_MODEL_NAME, verbose=False)
except Exception as e:
    print(f"[ERROR] Failed to load YOLO models: {e}. Check file paths or environment.")

safety_model.set_classes(SAFETY_BEHAVIOR_CLASSES)
print(f"[INFO] Safety model initialized with classes: {SAFETY_BEHAVIOR_CLASSES}")

if device == "cuda":
    try:
        tracking_model.to("cuda"); safety_model.to("cuda"); pose_model.to("cuda")
        print("[INFO] Using half precision (FP16) on CUDA.")
    except Exception:
        pass

# Global storage and state
track_history = {}; kalman_filters = {}; loitering_tracker = {}; 
drowsiness_tracker = {}; 
fight_proximity_tracker = {}  # Track sustained proximity between pairs
person_velocity_history = {}  # Track velocity history for movement analysis
active_camera_name = "classroom_1"  # Global camera switching state
H, _ = cv2.findHomography(SRC_POINTS, DST_POINTS)  


def initialize_csv_log():
    try:
        with open(LOG_FILE_PATH, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([
                "Timestamp", "Total_Persons", "FPS_Avg", "Alert_Status",
                "Behavior_Anomaly_Score", "Fight_Anomaly", "Fire_Anomaly", 
                "Discipline_Anomaly_Count", "Loitering_Students", "Active_Teaching_Time"
            ])
        print(f"[INFO] Logging initialized to {LOG_FILE_PATH}")
    except Exception as e:
        print(f"[ERROR] Could not initialize CSV log: {e}")

async def stream_data(websocket):
    """
    Main data streaming loop running inside the WebSocket server.
    Compatible with websockets library versions 11+ (path available via websocket.path).
    """
    global track_history, kalman_filters, loitering_tracker, drowsiness_tracker
    global fight_proximity_tracker, person_velocity_history, active_camera_name
    
    # Get path from websocket (for newer websockets versions)
    path = getattr(websocket, 'path', '/')
    
    # Use global active camera name
    current_camera = active_camera_name
    
    # --- Camera connection with multi-source support ---
    def connect_camera(camera_name):
        """Helper function to connect to a camera by name."""
        camera_source = CAMERA_SOURCES.get(camera_name, CAM_INDEX)
        is_corridor = camera_name == "corridor_a"
        
        if camera_source is None:
            print(f"[WARN] Camera source '{camera_name}' is not configured. Falling back to primary camera.")
            camera_source = CAMERA_SOURCES.get("classroom_1", CAM_INDEX)
            is_corridor = False
        
        if isinstance(camera_source, str) and camera_source.startswith("rtsp://"):
            cap = cv2.VideoCapture(camera_source)
            print(f"[INFO] Attempting RTSP connection: {camera_source[:20]}...")
        else:
            # For USB cameras, use optimized settings to prevent FPS drops and freezing
            cap = cv2.VideoCapture(camera_source, cv2.CAP_DSHOW)  # Use DirectShow on Windows for better USB camera support
            # CRITICAL: Set buffer size to 1 to prevent frame lag (prevents freezing when camera moves)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            # Set resolution for USB cameras
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            # Disable auto-focus and auto-exposure for faster processing (reduces lag)
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Manual exposure
            # Set FPS limit to prevent buffer buildup
            cap.set(cv2.CAP_PROP_FPS, 30)
            # Enable MJPEG codec for faster frame capture (better for moving cameras)
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            except:
                pass  # Some cameras don't support this, that's okay
            print(f"[INFO] Attempting camera index: {camera_source} (USB optimized for moving cameras)")
        
        return cap, is_corridor, camera_source
    
    cap, is_corridor_camera, camera_source = connect_camera(active_camera_name)
    
    if not cap.isOpened():
        # Fallback to primary camera if requested camera fails
        if current_camera != "classroom_1":
            print(f"[WARN] Camera '{current_camera}' unavailable. Falling back to primary camera.")
            current_camera = "classroom_1"
            active_camera_name = "classroom_1"
            cap, is_corridor_camera, camera_source = connect_camera(current_camera)
        
        if not cap.isOpened():
            error_msg = json.dumps({
                "error": f"CAMERA ERROR! Could not open camera source: {camera_source}. Check camera setup.",
                "person_count_total": 0,
                "avg_fps": 0,
                "bounding_boxes": [],
                "camera_name": current_camera,
                "is_corridor_camera": False
            })
            try:
                await websocket.send(error_msg)
            except:
                pass
            print(f"[ERROR] Could not open camera source: {camera_source}. Check Iriun setup or IP camera connection.")
            return
    
    print(f"[INFO] Successfully connected to camera: {current_camera} (source: {camera_source})")

    # Initial state setup
    prev_time_frame = time.time()
    fps_list = deque(maxlen=30)
    active_teaching_time_sec = 0.0
    last_zone_exit_time = time.strftime('%H:%M:%S', time.localtime())
    teacher_id = None 
    frame_count = 0 
    last_log_time = time.time()  # For periodic CSV logging
    
    print("[INFO] Client connected. Starting stream.")
    
    # Listen for camera switch commands
    async def handle_messages():
        nonlocal cap, is_corridor_camera, current_camera
        global active_camera_name
        try:
            async for message in websocket:
                try:
                    cmd = json.loads(message)
                    if cmd.get("command") == "switch_camera":
                        new_camera = cmd.get("camera_name", "classroom_1")
                        if new_camera in CAMERA_SOURCES:
                            print(f"[INFO] Camera switch requested to: {new_camera}")
                            # Release current camera
                            if cap.isOpened():
                                cap.release()
                            # Connect to new camera
                            current_camera = new_camera
                            active_camera_name = new_camera
                            cap, is_corridor_camera, _ = connect_camera(new_camera)
                            if not cap.isOpened():
                                print(f"[ERROR] Failed to switch to camera: {new_camera}, reverting...")
                                current_camera = "classroom_1"
                                active_camera_name = "classroom_1"
                                cap, is_corridor_camera, _ = connect_camera("classroom_1")
                except json.JSONDecodeError:
                    pass
                except Exception as e:
                    print(f"[ERROR] Error handling message: {e}")
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception as e:
            print(f"[ERROR] Message handler error: {e}")
    
    # Start message handler in background
    import asyncio
    message_task = asyncio.create_task(handle_messages())
    
    # Loop to capture, process, and send data
    while True:
        try:
            now = time.time()
            time_delta = now - prev_time_frame
            current_time = now
            
            # --- CORRIDOR ROAMING CHECK (Only if corridor camera is active and people detected) ---
            is_break = is_break_time()
            is_class = is_class_period()
            is_grace = is_in_grace_period()
            current_h, current_m = time.localtime().tm_hour, time.localtime().tm_min
            
            # Corridor alert only triggers if:
            # 1. We're using the corridor camera
            # 2. Not during break time
            # 3. Not during class period
            # 4. Not in grace period (3-4 minutes after class ends)
            # 5. People are detected in the corridor
            corridor_roaming_alert = False
            if is_corridor_camera and not is_break and not is_class and not is_grace:
                # Will be set to True if people detected (see below)
                pass

            break_time_remaining = None
            if is_break:
                for break_period in BREAK_TIMES:
                    start_h, start_m = break_period["start"]
                    end_h, end_m = break_period["end"]
                    current_time_minutes = current_h * 60 + current_m
                    end_time_minutes = end_h * 60 + end_m
                    
                    if start_h * 60 + start_m <= current_time_minutes < end_time_minutes:
                        remaining_seconds = (end_time_minutes * 60) - (current_time_minutes * 60 + time.localtime().tm_sec)
                        if remaining_seconds > 0:
                            remaining_minutes = int(remaining_seconds / 60)
                            break_time_remaining = f"{remaining_minutes}m"
                        break
            
            
            # Read frame from camera (simplified - no buffer flushing to prevent freezing)
            ret, frame = cap.read()
            if not ret: 
                await asyncio.sleep(0.01)
                continue

            # Resize frame for processing (optimized size for better FPS)
            frame = cv2.resize(frame, (1280, 720)) 
            H_frame, W_frame = frame.shape[:2]
            
            # Use same frame for display (no copy needed - reduces memory usage)
            display_frame = frame

            # --- MODEL INFERENCE (Optimized for speed - smaller size to prevent freezing) ---
            # Use smaller input size for faster processing (416px for better FPS)
            try:
                results_people = tracking_model.track(frame, conf=CONF_THR, iou=IOU_THR, tracker="botsort.yaml", classes=[0], imgsz=416, verbose=False, persist=True, show=False, save=False)
            except Exception as track_error:
                # Log error but continue - don't let errors cause freezing
                if frame_count % 30 == 0:  # Only log periodically to avoid spam
                    print(f"[WARNING] Tracking error (non-critical): {track_error}")
                # Create empty result to prevent crash
                class EmptyResult:
                    def __init__(self):
                        self.boxes = type('EmptyBoxes', (), {'__len__': lambda x: 0, '__iter__': lambda x: iter([])})()
                        self.id = None
                results_people = [type('EmptyResults', (), {'boxes': EmptyResult()})()]
            
            # Run safety and pose models less frequently (every 12th frame) to improve FPS and prevent freezing
            # Only run when needed to prevent freezing
            if frame_count % 12 == 0:
                try:
                    results_safety = safety_model.predict(frame, conf=SAFETY_DETECTION_CONF, iou=0.45, imgsz=192, verbose=False, stream=False) 
                    results_pose = pose_model.predict(frame, conf=0.5, imgsz=192, verbose=False, stream=False)
                except Exception:
                    # Create empty results on error
                    class EmptyResult:
                        def __init__(self):
                            self.boxes = type('EmptyBoxes', (), {'__len__': lambda x: 0})()
                            self.keypoints = None
                    results_safety = [EmptyResult()]
                    results_pose = [EmptyResult()]
            else:
                class EmptyResult:
                    def __init__(self):
                        self.boxes = type('EmptyBoxes', (), {'__len__': lambda x: 0})()
                        self.keypoints = None
                results_safety = [EmptyResult()]
                results_pose = [EmptyResult()] 

            # Reset current frame's dynamic metrics
            person_count_total = 0
            abnormal_fight_detected = False
            fall_detected = False
            fire_detected = False 
            phone_detected_frame = False 
            discipline_anomaly_count = 0
            max_anomaly_score = 0.0
            
            bounding_boxes = []
            person_data_for_proximity = []
            corridor_person_count = 0  # Track people in corridor for alert
            frame_keypoints_data = None  # Store keypoints for this frame

            # --- 3. SAFETY/BEHAVIORAL DETECTION (Zero-Shot) ---
            # Track sleeping persons to exclude from teacher identification
            sleeping_boxes = []  # Store sleeping detection boxes to match with person boxes
            if hasattr(results_safety[0], 'boxes') and len(results_safety[0].boxes) > 0:
                for box in results_safety[0].boxes:
                    tag_name = SAFETY_BEHAVIOR_CLASSES[int(box.cls.cpu().item())]
                    fx1, fy1, fx2, fy2 = box.xyxy[0].cpu().numpy().astype(int)
                    
                    # Track sleeping detections - these persons cannot be teachers
                    if tag_name == "sleeping":
                        sleeping_boxes.append((fx1, fy1, fx2, fy2))
                    
                    if tag_name == "phone use": 
                        phone_detected_frame = True
                        discipline_anomaly_count += 1
                    
                    if tag_name in ["fire", "smoke"]:
                        if (fx2 - fx1) * (fy2 - fy1) >= MIN_HARMFUL_FIRE_AREA: 
                            fire_detected = True
            
            # --- 4. PEOPLE TRACKING & BEHAVIORAL ANALYSIS ---
            if results_people[0].boxes is not None and results_people[0].boxes.id is not None:
                
                # Get pose keypoints for standing detection
                keypoints_data = results_pose[0].keypoints.xy.cpu().numpy() if (len(results_pose) > 0 and hasattr(results_pose[0], 'keypoints') and results_pose[0].keypoints is not None) else None
                
                # Advanced Teacher Identification Logic (Multi-Factor)
                # CRITICAL: Teacher must be STANDING and in TEACHING ZONE (near whiteboard/blackboard)
                teacher_scores = {}  # Track teacher likelihood for each person
                
                for i, box in enumerate(results_people[0].boxes):
                    track_id = int(box.id.cpu().item())
                    coords = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = coords.astype(int)
                    w, h = x2 - x1, y2 - y1
                    area = w * h
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    
                    # CRITICAL CHECK 1: Exclude sleeping persons
                    is_sleeping = False
                    for sleep_box in sleeping_boxes:
                        sx1, sy1, sx2, sy2 = sleep_box
                        # Check if person box overlaps with sleeping detection box
                        if not (x2 < sx1 or x1 > sx2 or y2 < sy1 or y1 > sy2):
                            is_sleeping = True
                            break
                    
                    if is_sleeping:
                        continue  # Skip this person - cannot be a teacher if sleeping
                    
                    # CRITICAL CHECK 2: Person MUST be in teaching zone (near whiteboard/blackboard)
                    in_teaching_zone = ACTIVE_TEACHING_ZONE[0] < center_x < ACTIVE_TEACHING_ZONE[2] and \
                                      ACTIVE_TEACHING_ZONE[1] < center_y < ACTIVE_TEACHING_ZONE[3]
                    
                    if not in_teaching_zone:
                        continue  # Skip - teacher must be in teaching zone
                    
                    # CRITICAL CHECK 3: Person MUST be standing (not lying down)
                    # Only check if pose data is available (every 6th frame)
                    if keypoints_data is not None and i < len(keypoints_data):
                        person_keypoints = keypoints_data[i]
                        is_standing = is_person_standing(person_keypoints, h, w)
                        
                        if not is_standing:
                            continue  # Skip - teacher must be standing
                    else:
                        # If pose data not available, use aspect ratio as fallback check
                        # Standing person should have height > width
                        aspect_ratio = h / (w + 1e-6)
                        if aspect_ratio < TEACHER_STANDING_ASPECT_RATIO_MIN:
                            continue  # Skip - person appears to be lying down (width > height)
                    
                    # If all critical checks pass, calculate teacher score
                    score = 0.0
                    
                    # Factor 1: Size/Area (35% weight) - Teachers are typically larger/taller
                    if area >= TEACHER_MIN_AREA_PX:
                        size_score = min(1.0, (area - TEACHER_MIN_AREA_PX) / (TEACHER_MIN_AREA_PX * 0.5))
                        score += size_score * 0.35
                    
                    # Factor 2: Height (35% weight) - Age estimation based on height
                    if h >= TEACHER_MIN_HEIGHT_PX:
                        height_score = min(1.0, (h - TEACHER_MIN_HEIGHT_PX) / 50.0)  # Normalize
                        # If height suggests adult (taller than typical student)
                        if h > STUDENT_MAX_HEIGHT_PX * 0.85:  # 85% of max student height
                            height_score = 1.0
                        score += height_score * 0.35
                    
                    # Factor 3: Position in teaching zone (20% weight) - Already verified, but add bonus
                    # Person is already in teaching zone (checked above), so give full weight
                    score += 0.20
                    
                    # Factor 4: Consistency (10% weight) - If previously identified as teacher
                    if track_id in track_history:
                        # Check if this person has been consistently in teaching zone
                        prev_x, prev_y, _ = track_history[track_id]
                        if ACTIVE_TEACHING_ZONE[0] < prev_x < ACTIVE_TEACHING_ZONE[2]:
                            score += 0.10
                    
                    teacher_scores[track_id] = score
                
                # Identify teacher as person with highest score (minimum threshold)
                if teacher_scores:
                    max_score = max(teacher_scores.values())
                    if max_score >= TEACHER_IDENTIFICATION_THRESHOLD:  # Use configurable threshold
                        teacher_id = max(teacher_scores, key=teacher_scores.get)
                    else:
                        teacher_id = None
                else:
                    teacher_id = None 

                # Store keypoints for this frame for fight detection (already retrieved above)
                frame_keypoints_data = keypoints_data
                
                for i, box in enumerate(results_people[0].boxes):
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int); w, h = x2 - x1, y2 - y1
                    track_id = int(box.id.cpu().item())
                    conf = box.conf.cpu().item()
                    area = w * h
                    aspect_ratio = w / (h + 1e-6)  # Width/Height ratio
                    
                    # SIMPLIFIED FILTERING (like original working version)
                    # Only check minimum size - model confidence already filters false positives
                    if w < MIN_W_PX or h < MIN_H_PX:
                        continue
                    
                    # All checks passed - this is a valid person detection
                    # Count this person immediately (track_id is unique per frame)
                    person_count_total += 1
                    
                    # Track corridor person count for roaming alert
                    if is_corridor_camera:
                        corridor_person_count += 1

                    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                    
                    # Proximity Data Collection (for Step 5)
                    person_data_for_proximity.append((track_id, center_x, center_y, w, h, y2))
                    
                    # --- COLLAPSE DETECTION LOGIC ---
                    if track_id in track_history:
                        prev_x, prev_y, prev_conf = track_history[track_id]
                        vertical_drop = center_y - prev_y
                        conf_drop = prev_conf - conf
                        
                        if (vertical_drop > COLLAPSE_DROP_THRESHOLD) and (conf_drop > COLLAPSE_CONFIDENCE_DROP):
                            fall_detected = True 
                            
                    track_history[track_id] = (center_x, center_y, conf) 

                    # Kalman Filter & Speed Calculation
                    if track_id not in kalman_filters: kalman_filters[track_id] = PersonKalmanFilter(center_x, center_y)
                    corrected_state = kalman_filters[track_id].predict_update(center_x, center_y)
                    smoothed_vx, smoothed_vy = corrected_state[2][0], corrected_state[3][0]
                    smoothed_speed = np.sqrt(smoothed_vx**2 + smoothed_vy**2)
                    
                    # --- ADAPTIVE BEHAVIORAL PROFILING (K-MEANS) ---
                    normalized_x = center_x / W_frame; normalized_y = center_y / H_frame
                    behavior_vector = np.array([smoothed_speed, normalized_x, normalized_y])
                    _, score = calculate_anomaly_score(behavior_vector, KMEANS_CENTERS, ANOMALY_DISTANCE_THRESHOLD)
                    
                    if score > max_anomaly_score: max_anomaly_score = score
                    
                    # --- AI-DRIVEN DISCIPLINARY (POSE/DROWSINESS) ---
                    if keypoints_data is not None and i < len(keypoints_data):
                        is_disengaged = analyze_pose_for_disengagement(keypoints_data[i])
                        
                        # Sustained Drowsiness Check
                        if is_disengaged and frame_count % DROWSINESS_CHECK_INTERVAL == 0:
                            if track_id not in drowsiness_tracker:
                                drowsiness_tracker[track_id] = current_time 
                            elif (current_time - drowsiness_tracker[track_id]) > DROWSINESS_TIME_SEC:
                                discipline_anomaly_count += 1
                                
                        elif not is_disengaged and track_id in drowsiness_tracker:
                            del drowsiness_tracker[track_id] 

                    # Loitering Check: Must not be teacher AND not in the teaching zone
                    if smoothed_speed < LOITERING_SPEED_THR and track_id != teacher_id and not (ACTIVE_TEACHING_ZONE[0] < center_x < ACTIVE_TEACHING_ZONE[2]):  
                        if track_id not in loitering_tracker: loitering_tracker[track_id] = current_time
                    else:
                        if track_id in loitering_tracker: del loitering_tracker[track_id]

                    # --- TEACHER PRODUCTIVITY TIME ACCUMULATION ---
                    box_color_hex = "#00F0FF" # Neon Blue (Default)
                    if track_id == teacher_id:
                        if ACTIVE_TEACHING_ZONE[0] < center_x < ACTIVE_TEACHING_ZONE[2] and smoothed_speed < 25.0: 
                            active_teaching_time_sec += time_delta
                            box_color_hex = "#00FF94" # Neon Green (Active Teacher)
                        else:
                            last_zone_exit_time = time.strftime('%H:%M:%S', time.localtime())
                            box_color_hex = "#FFB800" # Neon Amber (Teacher outside zone)
                    
                    # Store Bounding Box data for the frontend canvas
                    # Determine label: Teacher or Student
                    if track_id == teacher_id:
                        person_label = "Teacher"
                    else:
                        # Check if person appears to be a student (smaller, younger-looking)
                        if h < STUDENT_MAX_HEIGHT_PX and (x2 - x1) * (y2 - y1) < STUDENT_MAX_AREA_PX:
                            person_label = "Student"
                        else:
                            person_label = "Person"  # Unknown/uncertain
                    
                    bounding_boxes.append({
                        "x1": x1 / W_frame,
                        "y1": y1 / H_frame,
                        "x2": (x2 - x1) / W_frame, # Normalized Width (W)
                        "y2": (y2 - y1) / H_frame, # Normalized Height (H)
                        "label": person_label,
                        "track_id": track_id,
                        "color": box_color_hex
                    })
                    
                    # Draw bounding box on display frame (removed label to avoid duplication with frontend overlay)
                    color_bgr = tuple(int(box_color_hex[i:i+2], 16) for i in (5, 3, 1))  # Convert hex to BGR
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color_bgr, 2)
                    # Label removed - frontend canvas will handle labels to avoid duplication
                    
            # --- 5. INDUSTRIAL-GRADE FIGHT DETECTION (Multi-Factor Analysis) ---
            # Track velocity for each person
            for i, (track_id, center_x, center_y, w, h, y2) in enumerate(person_data_for_proximity):
                if track_id not in person_velocity_history:
                    person_velocity_history[track_id] = deque(maxlen=10)  # Last 10 frames
                
                # Calculate velocity from previous position
                if track_id in track_history:
                    prev_x, prev_y, _ = track_history[track_id]
                    vx = center_x - prev_x
                    vy = center_y - prev_y
                    velocity = np.sqrt(vx**2 + vy**2)
                    person_velocity_history[track_id].append(velocity)
                else:
                    person_velocity_history[track_id].append(0.0)
            
            # Multi-factor fight detection for each pair
            for i in range(len(person_data_for_proximity)):
                for j in range(i + 1, len(person_data_for_proximity)):
                    id_i, cx_i, cy_i, w_i, h_i, y2_i = person_data_for_proximity[i]
                    id_j, cx_j, cy_j, w_j, h_j, y2_j = person_data_for_proximity[j]
                    
                    # Factor 1: Proximity Check (normalized distance)
                    center_dist = np.sqrt((cx_i - cx_j)**2 + (cy_i - cy_j)**2)
                    avg_person_size = (w_i + h_i + w_j + h_j) / 4
                    normalized_dist = center_dist / (avg_person_size + 1e-6)
                    
                    # Factor 2: Movement Speed Analysis
                    avg_speed_i = np.mean(person_velocity_history.get(id_i, deque([0.0]))) if id_i in person_velocity_history else 0.0
                    avg_speed_j = np.mean(person_velocity_history.get(id_j, deque([0.0]))) if id_j in person_velocity_history else 0.0
                    max_speed = max(avg_speed_i, avg_speed_j)
                    high_speed_movement = max_speed > FIGHT_SPEED_THRESHOLD
                    
                    # Factor 3: Aggressive Movement Pattern (rapid direction changes)
                    velocity_changes_i = 0
                    velocity_changes_j = 0
                    if id_i in person_velocity_history and len(person_velocity_history[id_i]) > 1:
                        vel_list_i = list(person_velocity_history[id_i])
                        velocity_changes_i = sum(abs(vel_list_i[k] - vel_list_i[k-1]) for k in range(1, len(vel_list_i)))
                    if id_j in person_velocity_history and len(person_velocity_history[id_j]) > 1:
                        vel_list_j = list(person_velocity_history[id_j])
                        velocity_changes_j = sum(abs(vel_list_j[k] - vel_list_j[k-1]) for k in range(1, len(vel_list_j)))
                    aggressive_movement = (velocity_changes_i > FIGHT_AGGRESSIVE_MOVEMENT_THRESHOLD or 
                                          velocity_changes_j > FIGHT_AGGRESSIVE_MOVEMENT_THRESHOLD)
                    
                    # Factor 4: Pose Analysis (if available)
                    pose_aggressive = False
                    if FIGHT_POSE_ANALYSIS_ENABLED and frame_keypoints_data is not None:
                        # Match keypoints to person indices (keypoints order should match person detection order)
                        kp_i = None
                        kp_j = None
                        # Find keypoints for person i and j by matching with person_data_for_proximity indices
                        person_i_idx = next((idx for idx, p in enumerate(person_data_for_proximity) if p[0] == id_i), None)
                        person_j_idx = next((idx for idx, p in enumerate(person_data_for_proximity) if p[0] == id_j), None)
                        
                        if person_i_idx is not None and person_i_idx < len(frame_keypoints_data):
                            kp_i = frame_keypoints_data[person_i_idx]
                        if person_j_idx is not None and person_j_idx < len(frame_keypoints_data):
                            kp_j = frame_keypoints_data[person_j_idx]
                        
                        if kp_i is not None and kp_j is not None and kp_i.shape[0] >= 17 and kp_j.shape[0] >= 17:
                                # Check for raised arms (shoulder to wrist distance vs body height)
                                # Aggressive poses typically have arms extended upward or outward
                                shoulder_i_y = (kp_i[5, 1] + kp_i[6, 1]) / 2  # Average shoulder Y
                                wrist_i_y = min(kp_i[9, 1] if kp_i[9, 2] > 0.5 else shoulder_i_y,
                                              kp_i[10, 1] if kp_i[10, 2] > 0.5 else shoulder_i_y)
                                body_height_i = abs(kp_i[11, 1] - kp_i[0, 1])  # Nose to hip
                                
                                # If wrists are significantly above shoulders, could indicate aggressive pose
                                arm_raised_i = (shoulder_i_y - wrist_i_y) > (body_height_i * 0.15) if body_height_i > 0 else False
                                
                                # Similar for person j
                                shoulder_j_y = (kp_j[5, 1] + kp_j[6, 1]) / 2
                                wrist_j_y = min(kp_j[9, 1] if kp_j[9, 2] > 0.5 else shoulder_j_y,
                                              kp_j[10, 1] if kp_j[10, 2] > 0.5 else shoulder_j_y)
                                body_height_j = abs(kp_j[11, 1] - kp_j[0, 1])
                                arm_raised_j = (shoulder_j_y - wrist_j_y) > (body_height_j * 0.15) if body_height_j > 0 else False
                                
                                pose_aggressive = arm_raised_i or arm_raised_j
                    
                    # Factor 5: Sustained Proximity Duration
                    pair_key = tuple(sorted([id_i, id_j]))
                    is_close = normalized_dist < FIGHT_PROXIMITY_THRESHOLD
                    
                    if is_close:
                        if pair_key not in fight_proximity_tracker:
                            fight_proximity_tracker[pair_key] = current_time
                        proximity_duration = current_time - fight_proximity_tracker[pair_key]
                    else:
                        if pair_key in fight_proximity_tracker:
                            del fight_proximity_tracker[pair_key]
                        proximity_duration = 0.0
                    
                    # Multi-Factor Scoring System (Industrial-Grade)
                    fight_score = 0.0
                    
                    # Proximity factor (30% weight) - must be close
                    if is_close:
                        fight_score += 0.3
                    
                    # Duration factor (25% weight) - must be sustained
                    if proximity_duration >= FIGHT_MIN_DURATION_SEC:
                        fight_score += 0.25
                    
                    # Speed factor (20% weight) - high speed movement
                    if high_speed_movement:
                        fight_score += 0.20
                    
                    # Aggressive movement factor (15% weight) - rapid changes
                    if aggressive_movement:
                        fight_score += 0.15
                    
                    # Pose factor (10% weight) - aggressive poses
                    if pose_aggressive:
                        fight_score += 0.10
                    
                    # Only trigger if confidence threshold is met
                    if fight_score >= FIGHT_CONFIDENCE_THRESHOLD:
                        abnormal_fight_detected = True
                        # Log the fight detection with details
                        print(f"[ALERT] Fight detected: Pair ({id_i}, {id_j}), Score: {fight_score:.2f}, "
                              f"Proximity: {normalized_dist:.2f}, Duration: {proximity_duration:.1f}s, "
                              f"Speed: {max_speed:.1f}, Aggressive: {aggressive_movement}")
            
            # --- CORRIDOR ROAMING ALERT (Set based on actual detection) ---
            # Only alert if: corridor camera active, not break, not class, not grace period, and people detected
            if is_corridor_camera and not is_break and not is_class and not is_grace and corridor_person_count >= MIN_CORRIDOR_PERSONS_FOR_ALERT:
                corridor_roaming_alert = True

            # --- 6. Status/Metric Update for Frontend ---
            fps = 1 / (time_delta + 1e-6)
            fps_list.append(fps)
            avg_fps = sum(fps_list) / len(fps_list)
            
            total_loitering_students = sum(1 for _, start_time in loitering_tracker.items() if current_time - start_time > LOITERING_TIME_SEC)
            total_drowsy_students = sum(1 for _, start_time in drowsiness_tracker.items() if current_time - start_time > DROWSINESS_TIME_SEC)
            
            # Create smaller frame for transmission (optimized size for speed - prevent freezing)
            # Resize to 640x360 for faster encoding and transmission
            transmission_frame = cv2.resize(display_frame, (640, 360))
            
            # Periodic CSV Logging
            if current_time - last_log_time >= LOG_INTERVAL_SECONDS:
                try:
                    alert_status = "Normal"
                    if abnormal_fight_detected:
                        alert_status = "Fight"
                    elif fall_detected:
                        alert_status = "Fall"
                    elif fire_detected:
                        alert_status = "Fire"
                    elif phone_detected_frame:
                        alert_status = "Phone"
                    
                    with open(LOG_FILE_PATH, mode='a', newline='') as file:
                        writer = csv.writer(file)
                        writer.writerow([
                            time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()),
                            person_count_total,
                            round(avg_fps, 2),
                            alert_status,
                            round(max_anomaly_score, 2),
                            abnormal_fight_detected,
                            fire_detected,
                            discipline_anomaly_count,
                            total_loitering_students,
                            round(active_teaching_time_sec, 2)
                        ])
                    last_log_time = current_time
                except Exception as log_error:
                    print(f"[WARN] Failed to write CSV log: {log_error}")
            
            # Memory cleanup: Remove old tracking data (prevent memory leaks)
            if frame_count % 300 == 0:  # Every 300 frames (~12 seconds at 25 FPS)
                # Clean up old track history (keep only active tracks)
                active_track_ids = set(track_id for track_id, _, _, _, _, _ in person_data_for_proximity)
                inactive_tracks = [tid for tid in track_history.keys() if tid not in active_track_ids]
                for tid in inactive_tracks:
                    if tid in track_history:
                        del track_history[tid]
                
                # Clean up velocity history (keep only active tracks)
                inactive_velocity = [tid for tid in person_velocity_history.keys() if tid not in active_track_ids]
                for tid in inactive_velocity:
                    if tid in person_velocity_history:
                        del person_velocity_history[tid]
                
                # Clean up old fight proximity tracker (remove pairs not seen in 10 seconds)
                current_pairs = set(tuple(sorted([person_data_for_proximity[i][0], person_data_for_proximity[j][0]])) 
                                  for i in range(len(person_data_for_proximity)) 
                                  for j in range(i+1, len(person_data_for_proximity)))
                inactive_pairs = [pair for pair in fight_proximity_tracker.keys() 
                                if pair not in current_pairs and (current_time - fight_proximity_tracker[pair] >= 10.0)]
                for pair in inactive_pairs:
                    if pair in fight_proximity_tracker:
                        del fight_proximity_tracker[pair]
            
            # Encode frame as JPEG (optimized for speed - lower quality to prevent freezing)
            try:
                encode_params = [cv2.IMWRITE_JPEG_QUALITY, 60]  # Lower quality for faster encoding
                _, buffer = cv2.imencode('.jpg', transmission_frame, encode_params)
                frame_base64 = base64.b64encode(buffer).decode('utf-8')
            except Exception:
                frame_base64 = ""  # Send empty frame if encoding fails
            
            dashboard_data = {
                "person_count_total": person_count_total,
                "avg_fps": avg_fps,
                "active_teaching_time_sec": active_teaching_time_sec,
                "last_zone_exit_time": last_zone_exit_time,
                "max_anomaly_score": min(max_anomaly_score, 10.0),
                
                "corridor_roaming_alert": corridor_roaming_alert,
                "abnormal_fight_detected": abnormal_fight_detected,
                "fall_detected": fall_detected,
                "fire_detected": fire_detected,
                "phone_detected": phone_detected_frame,
                "drowsiness_alert": total_drowsy_students > 0,
                "loitering_alert": total_loitering_students > 0,
                
                "is_break_time": is_break,
                "break_time_remaining": break_time_remaining,
                "bounding_boxes": bounding_boxes,
                "frame": frame_base64,  # Base64 encoded JPEG frame
                "camera_name": current_camera,
                "is_corridor_camera": is_corridor_camera,
                "connection_status": "connected",
                "is_class_period": is_class,
                "is_grace_period": is_grace,
                "timestamp": time.time(),
            }

            # Send the JSON data over the WebSocket (optimized to prevent freezing)
            try:
                # Convert to JSON string once (more efficient)
                json_data = json.dumps(dashboard_data)
                # Send directly - WebSocket handles buffering internally
                await websocket.send(json_data)
            except (websockets.exceptions.ConnectionClosed, websockets.exceptions.ConnectionClosedOK, websockets.exceptions.ConnectionClosedError):
                print("[INFO] Client disconnected during send.")
                break
            except Exception as send_error:
                # Silent continue - don't log or skip frames as it causes freezing
                pass
            
            # Optimized sleep - target at least 20 FPS (minimum requirement)
            elapsed = time.time() - now
            target_frame_time = 1.0 / 20.0  # Target 20 FPS (minimum requirement)
            
            # Only sleep if we're processing too fast (to maintain consistent FPS)
            # Use minimal sleep to prevent freezing
            if elapsed < target_frame_time:
                sleep_time = target_frame_time - elapsed
                if sleep_time > 0.01:  # Only sleep if more than 10ms remaining
                    await asyncio.sleep(min(sleep_time, 0.03))  # Cap sleep at 30ms max to prevent freezing
            
            # Never skip frames - always process and send to prevent freezing
            
            prev_time_frame = now 
            frame_count += 1
            
        except websockets.exceptions.ConnectionClosedOK:
            print("[INFO] Client disconnected.")
            break
        except Exception as e:
            # Added a critical check for camera error to prevent repeated tracebacks on connection failure
            if "VideoCapture" in str(e) or "empty" in str(e):
                print(f"[ERROR] Camera stream error: {e}. Retrying capture...")
                cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_ANY)
            else:
                # Log the specific error that continues to happen
                print(f"[ERROR] An unexpected error occurred in the stream: {e}")
            await asyncio.sleep(1)

# --- ASYNC MAIN RUNNER ---

def start_server():
    """Returns the awaitable coroutine for the WebSocket server."""
    # This function defines the handler (stream_data) with the necessary arguments.
    return websockets.serve(stream_data, "0.0.0.0", 8000)

async def main_async_runner():
    """Main function to start and run the asyncio event loop."""
    server = await start_server()
    
    print("--------------------------------------------------")
    print("[INFO] AI-CMS Backend Starting...")
    print(f"[INFO] Listening on ws://0.0.0.0:8000")
    print("--------------------------------------------------")
    
    await server.wait_closed()


if __name__ == "__main__":
    initialize_csv_log()
    
    try:
        asyncio.run(main_async_runner())
    except KeyboardInterrupt:
        print("\n[INFO] Server stopped by user.")
    except Exception as e:
        print(f"[FATAL ERROR] Failed to run asyncio loop: {e}")