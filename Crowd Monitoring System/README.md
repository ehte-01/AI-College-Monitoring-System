# AI College Monitoring System (AI-CMS)

A real-time crowd monitoring and behavioral analysis system for educational institutions using AI and computer vision.

## 🎯 Features

- **Real-time Person Detection & Tracking**: Accurate person counting using YOLOv8
- **Teacher Identification**: Multi-factor system identifying teachers based on standing position and teaching zone
- **Multi-Camera Support**: Support for multiple cameras (USB, IP cameras, Iriun Webcam)
- **Behavioral Analysis**: Anomaly detection, fight detection, loitering detection
- **Safety Monitoring**: Fire detection, fall detection, phone use detection
- **Timetable Integration**: Corridor monitoring with grace periods based on class schedules
- **Real-time Dashboard**: Modern React-based dashboard with live video feed
- **Alert System**: Comprehensive alert logging and notification system
- **CSV Logging**: Automated data logging for analysis

## 🚀 Quick Start

### Prerequisites

```bash
pip install opencv-python ultralytics torch numpy websockets
```

### Running the System

1. **Start the Backend:**
```bash
python AI_College_Monitoring_System.py
```

2. **Open the Dashboard:**
   - Open `ai_cms_dashboard.html` in a web browser
   - Default credentials: `admin` / `admin`

3. **Access:**
   - WebSocket Server: `ws://localhost:8000`
   - Dashboard: Open the HTML file in browser

## 📁 Project Structure

```
Crowd Monitoring System/
├── AI_College_Monitoring_System.py  # Main backend server
├── ai_cms_dashboard.html            # Frontend dashboard
├── bytetrack/                       # ByteTrack tracker implementation
├── bytetrack.yaml                   # Tracker configuration
├── *.pt                             # YOLO model files
└── README.md                        # This file
```

## ⚙️ Configuration

### Camera Setup

Edit `CAMERA_SOURCES` in `AI_College_Monitoring_System.py`:

```python
CAMERA_SOURCES = {
    "classroom_1": 0,  # USB camera index or RTSP URL
    "classroom_2": 2,
    "corridor_a": 1
}
```

### Detection Thresholds

```python
CONF_THR = 0.30        # Confidence threshold
MIN_W_PX = 25          # Minimum width
MIN_H_PX = 45          # Minimum height
```

## 🎨 Dashboard Features

- **Live Video Feed**: Real-time video with bounding boxes
- **Person Counting**: Total persons detected
- **Alert Log**: Active alerts and notifications
- **Teaching Productivity**: Teacher activity tracking
- **Behavioral Profile**: Anomaly score visualization
- **Camera Switching**: Switch between multiple cameras
- **Light/Dark Mode**: Theme toggle
- **CSV Export**: Download monitoring logs

## 🔧 System Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- Webcam or IP camera
- Modern web browser (Chrome, Firefox, Edge)

## 📊 Performance

- **Target FPS**: 20+ FPS
- **Detection Accuracy**: High (YOLOv8)
- **Latency**: Low (<100ms)
- **Multi-Camera**: Supported

## 🛠️ Technologies

- **Backend**: Python, OpenCV, YOLOv8, WebSockets
- **Frontend**: React, Tailwind CSS, Chart.js
- **AI Models**: YOLOv8n (tracking), YOLOv8m-world (safety), YOLOv8n-pose (pose)

## 📝 License

This project is for educational and institutional use.

## 👤 Author

MOHAMMAD EHTESHAM

## 🔄 Version

Current Version: Production Ready
Last Updated: 2025

