# FormSight

FormSight is a Web-Based Calisthenics Form Tracker that utilizes computer vision to monitor your workout form in real-time. By leveraging a YOLO pose estimation model, it accurately tracks your skeletal keypoints and calculates joint angles to ensure proper form and count your repetitions.

## Features

- **Real-Time Pose Estimation:** Uses the YOLO26 model to perform fast, CPU-optimized skeletal tracking via your webcam.
- **Multiple Exercises Supported:** Currently supports tracking for Pull-ups, Push-ups, and Squats.
- **Live Repetition Counting:** Automatically counts your reps based on strict joint angle thresholds.
- **Dynamic Threshold Calibration:** Adjust the "up" and "down" state angle thresholds on the fly using the web interface without interrupting the video feed.
- **Visual Feedback:** Displays a live video feed with overlaid skeletal keypoints, calculated joint angles, and current repetition count.

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn
- **Computer Vision / ML:** OpenCV, Ultralytics YOLO (Pose)
- **Frontend:** HTML, CSS, JavaScript (Vanilla)

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sugarDLucx/FormSight.git
   cd FormSight
   ```

2. **Set up a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install fastapi uvicorn opencv-python ultralytics numpy pydantic
   ```

## Usage

1. **Start the FastAPI server:**
   ```bash
   python -m uvicorn app:app --host 0.0.0.0 --port 8000
   ```

2. **Open the web interface:**
   Navigate to `http://localhost:8000` in your web browser.

3. **Track your workout:**
   - Allow camera permissions if prompted.
   - Select your exercise from the dropdown menu.
   - Adjust the form thresholds if necessary to match your body mechanics.
   - Start your workout and let FormSight count your reps!

## Project Structure

- `app.py`: The main FastAPI application handling routing, video streaming, and state management.
- `index.html`: The frontend user interface containing the video player, exercise selector, and threshold sliders.
- `form_tracker.py`: Local Python script for testing the form tracking logic independently of the web application.
- `yolo26n-pose.pt`: The YOLO Nano Pose model weights used for inference.

## License

This project is licensed under the MIT License.
