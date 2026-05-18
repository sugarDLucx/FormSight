import cv2
import numpy as np
from ultralytics import YOLO

def calculate_angle(a, b, c):
    """
    Step 2: Helper function to calculate the angle between three points.
    a: [x, y] (e.g., Shoulder)
    b: [x, y] (e.g., Elbow)
    c: [x, y] (e.g., Wrist)
    Returns the absolute inner angle in degrees.
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    # Calculate radians using arctan2
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    # Ensure angle is <= 180 (the inner joint angle)
    if angle > 180.0:
        angle = 360 - angle
        
    return angle

def main():
    # Step 1: Set up the OpenCV video capture loop and load the YOLO26 pose model
    # Note: Initializing YOLO with 'yolo26n-pose.pt' as requested. 
    model = YOLO('yolo26n-pose.pt')
    
    # Initialize video capture from default laptop camera (index 0)
    cap = cv2.VideoCapture(0)
    
    # Step 4: Repetition Logic (State Machine) variables
    rep_count = 0
    stage = None # Tracks whether the user is in the 'up' or 'down' phase
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame. Exiting...")
            break
            
        # Step 3: Run model inference. Extract keypoints.
        # Enforcing CPU inference to prevent CUDA-related crashes
        try:
            results = model(frame, device='cpu', verbose=False)
        except Exception as e:
            # Handle potential inference errors gracefully
            print(f"Inference error: {e}")
            continue

        # Process the detected keypoints
        if len(results) > 0 and results[0].keypoints is not None:
            keypoints = results[0].keypoints
            
            # Using the primary detected person in the frame
            if len(keypoints.xy) > 0:
                xy = keypoints.xy[0].cpu().numpy() # Shape: (17, 2)
                
                # Check confidence if available, otherwise assume 1.0
                conf = keypoints.conf[0].cpu().numpy() if keypoints.conf is not None else np.ones(17)
                
                # Determine which arm is more visible (left or right)
                # COCO Indices: Shoulder(5,6), Elbow(7,8), Wrist(9,10)
                left_arm_conf = conf[5] + conf[7] + conf[9]
                right_arm_conf = conf[6] + conf[8] + conf[10]
                
                # Choose the arm with the highest confidence sum (threshold > 1.5 out of 3.0)
                if left_arm_conf > right_arm_conf and left_arm_conf > 1.5:
                    shoulder, elbow, wrist = xy[5], xy[7], xy[9]
                elif right_arm_conf >= left_arm_conf and right_arm_conf > 1.5:
                    shoulder, elbow, wrist = xy[6], xy[8], xy[10]
                else:
                    # Neither arm is confidently visible
                    shoulder = elbow = wrist = None

                # Proceed only if the joints are valid and not out of frame (0,0)
                if shoulder is not None and elbow is not None and wrist is not None:
                    if not (np.array_equal(shoulder, [0, 0]) or np.array_equal(elbow, [0, 0]) or np.array_equal(wrist, [0, 0])):
                        
                        # Step 3: Calculate the elbow angle
                        angle = calculate_angle(shoulder, elbow, wrist)
                        
                        # Step 4: State Machine Logic for reps
                        # Down state: Elbow angle > 160 (dead hang)
                        # Up state: Elbow angle < 60 (top of the pull)
                        if angle > 160:
                            # If we were previously in the 'up' state, and now we are 'down', a rep is completed.
                            if stage == 'up':
                                rep_count += 1
                            stage = 'down'
                        elif angle < 60 and stage == 'down':
                            # Transition to 'up' phase
                            stage = 'up'
                            
                        # Step 5: Visual Overlay for lines and angle
                        # Draw skeletal connections (shoulder -> elbow -> wrist)
                        cv2.line(frame, tuple(shoulder.astype(int)), tuple(elbow.astype(int)), (255, 255, 255), 3)
                        cv2.line(frame, tuple(elbow.astype(int)), tuple(wrist.astype(int)), (255, 255, 255), 3)
                        
                        # Highlight the joint points
                        cv2.circle(frame, tuple(shoulder.astype(int)), 6, (0, 0, 255), -1)
                        cv2.circle(frame, tuple(elbow.astype(int)), 6, (0, 255, 0), -1)
                        cv2.circle(frame, tuple(wrist.astype(int)), 6, (255, 0, 0), -1)
                        
                        # Display the angle value near the elbow
                        cv2.putText(frame, str(int(angle)), 
                                    tuple((elbow + [15, 0]).astype(int)), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # Step 5: Visual Overlay for UI elements (Rep Counter & State)
        # Add a dark semi-transparent background box for the text to improve visibility
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (250, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Display the rep count
        cv2.putText(frame, f'REPS: {rep_count}', (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Display the current movement state (Up/Down)
        state_str = stage.upper() if stage else "UNKNOWN"
        cv2.putText(frame, f'STATE: {state_str}', (20, 85), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        
        # Output the frame to the screen
        cv2.imshow('Calisthenics Form Tracker', frame)
        
        # Clean exit when 'q' is pressed
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    # Release hardware resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
