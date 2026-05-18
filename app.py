import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO
import threading

app = FastAPI()

# Global state to manage form tracking
state = {
    'exercise': 'pullup',
    'rep_count': 0,
    'stage': None,
    'thresholds': {
        'pullup': {'up': 60, 'down': 160},
        'pushup': {'up': 160, 'down': 80},
        'squat': {'up': 160, 'down': 90}
    }
}

# State lock for thread-safe updates
state_lock = threading.Lock()

# Load YOLO26 model
model = YOLO('yolo26n-pose.pt')

# Pydantic models for API requests
class ExerciseUpdate(BaseModel):
    exercise: str

class ThresholdUpdate(BaseModel):
    up_threshold: int
    down_threshold: int

def calculate_angle(a, b, c):
    """Calculates the absolute inner angle between three points."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

def process_frame(frame):
    """Processes a single frame for pose estimation and state updates."""
    global state
    
    with state_lock:
        current_exercise = state['exercise']
        up_thresh = state['thresholds'][current_exercise]['up']
        down_thresh = state['thresholds'][current_exercise]['down']
        current_stage = state['stage']
        reps = state['rep_count']

    # Inference (CPU mode as per constraints)
    try:
        results = model(frame, device='cpu', verbose=False)
    except Exception as e:
        print(f"Inference error: {e}")
        return frame

    if len(results) > 0 and results[0].keypoints is not None:
        keypoints = results[0].keypoints
        if len(keypoints.xy) > 0:
            xy = keypoints.xy[0].cpu().numpy()
            conf = keypoints.conf[0].cpu().numpy() if keypoints.conf is not None else np.ones(17)

            # Determine keypoint indices based on exercise
            if current_exercise in ['pullup', 'pushup']:
                # Shoulder, Elbow, Wrist
                idx_l = [5, 7, 9]
                idx_r = [6, 8, 10]
            elif current_exercise == 'squat':
                # Hip, Knee, Ankle
                idx_l = [11, 13, 15]
                idx_r = [12, 14, 16]

            # Choose the most confident side
            left_conf = sum(conf[i] for i in idx_l)
            right_conf = sum(conf[i] for i in idx_r)

            if left_conf > right_conf and left_conf > 1.5:
                p1, p2, p3 = xy[idx_l[0]], xy[idx_l[1]], xy[idx_l[2]]
            elif right_conf >= left_conf and right_conf > 1.5:
                p1, p2, p3 = xy[idx_r[0]], xy[idx_r[1]], xy[idx_r[2]]
            else:
                p1 = p2 = p3 = None

            # Process valid points
            if p1 is not None and p2 is not None and p3 is not None:
                if not (np.array_equal(p1, [0, 0]) or np.array_equal(p2, [0, 0]) or np.array_equal(p3, [0, 0])):
                    angle = calculate_angle(p1, p2, p3)
                    
                    # Update State Machine
                    with state_lock:
                        if current_exercise == 'pullup':
                            if angle > down_thresh:
                                if state['stage'] == 'up':
                                    state['rep_count'] += 1
                                state['stage'] = 'down'
                            elif angle < up_thresh and state['stage'] in ['down', None]:
                                state['stage'] = 'up'
                        elif current_exercise in ['pushup', 'squat']:
                            if angle > up_thresh:
                                if state['stage'] == 'down':
                                    state['rep_count'] += 1
                                state['stage'] = 'up'
                            elif angle < down_thresh and state['stage'] in ['up', None]:
                                state['stage'] = 'down'
                    
                    # Visual Overlay
                    cv2.line(frame, tuple(p1.astype(int)), tuple(p2.astype(int)), (255, 255, 255), 3)
                    cv2.line(frame, tuple(p2.astype(int)), tuple(p3.astype(int)), (255, 255, 255), 3)
                    cv2.circle(frame, tuple(p1.astype(int)), 6, (0, 0, 255), -1)
                    cv2.circle(frame, tuple(p2.astype(int)), 6, (0, 255, 0), -1)
                    cv2.circle(frame, tuple(p3.astype(int)), 6, (255, 0, 0), -1)
                    cv2.putText(frame, str(int(angle)), tuple((p2 + [15, 0]).astype(int)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    return frame

def generate_frames():
    """Generator function to yield MJPEG frames."""
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process frame
        frame = process_frame(frame)
        
        # Encode as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
               
    cap.release()

@app.get("/")
def read_index():
    """Serves the index.html frontend."""
    with open("index.html", "r") as f:
        return HTMLResponse(content=f.read())

@app.get("/video_feed")
def video_feed():
    """Returns the multipart MJPEG stream."""
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/state")
def get_state():
    """Returns current repetition and form state."""
    with state_lock:
        return {
            "exercise": state['exercise'],
            "rep_count": state['rep_count'],
            "stage": state['stage'],
            "thresholds": state['thresholds'][state['exercise']]
        }

@app.post("/set_exercise")
def set_exercise(update: ExerciseUpdate):
    """Updates the active exercise and resets state."""
    with state_lock:
        if update.exercise in state['thresholds']:
            state['exercise'] = update.exercise
            state['rep_count'] = 0
            state['stage'] = None
            return {"status": "success", "exercise": state['exercise']}
    return {"status": "error", "message": "Invalid exercise"}

@app.post("/update_thresholds")
def update_thresholds(update: ThresholdUpdate):
    """Updates the thresholds dynamically."""
    with state_lock:
        ex = state['exercise']
        state['thresholds'][ex]['up'] = update.up_threshold
        state['thresholds'][ex]['down'] = update.down_threshold
        return {"status": "success", "thresholds": state['thresholds'][ex]}

# Run instructions:
# uvicorn app:app --host 0.0.0.0 --port 8000
