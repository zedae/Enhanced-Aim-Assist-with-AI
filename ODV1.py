import cv2
import numpy as np
import win32api
import win32con
from mss import mss
from ultralytics import YOLO
import time

# --- CONFIGURATION ---
# 1. FOV Size: The size of the square box to capture in the center.
#    320 is good for 1080p. Use 640 for 4K.
FOV_SIZE = 320 

# 2. Model: Use 'yolov8n.pt' for speed, or 'yolov8m.pt' for better accuracy.
#    If you downloaded a game-specific model (e.g., 'csgo.pt'), put its name here.
MODEL_FILE = 'yolov8n.pt'

# 3. Settings
CONFIDENCE_THRESHOLD = 0.50  # AI must be 50% sure
AIM_SPEED = 0.8             # 0.1 (Slow/Smooth) to 1.0 (Instant/Snappy)
Y_OFFSET = -15               # Aim offset: negative is UP (Head), positive is DOWN (Body)

# --- MOUSE FUNCTIONS ---
def is_mouse_down():
    """Checks if the Left Mouse Button (0x01) is being held."""
    return win32api.GetAsyncKeyState(0x01) < 0

def move_mouse_relative(dx, dy):
    """Moves the mouse relative to its current position (essential for 3D games)."""
    # MOUSEEVENTF_MOVE (0x0001) tells Windows this is a relative move.
    win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, int(dx), int(dy), 0, 0)

# --- MAIN LOOP ---
def main():
    # Load the model
    print(f"Loading {MODEL_FILE}...")
    model = YOLO(MODEL_FILE)

    # Initialize Screen Capture (MSS)
    with mss() as sct:
        # Get the primary monitor resolution
        monitor = sct.monitors[1]
        screen_w = monitor["width"]
        screen_h = monitor["height"]

        # Calculate the Center FOV Box
        # We only want to capture the middle square of the screen.
        left = (screen_w - FOV_SIZE) // 2
        top  = (screen_h - FOV_SIZE) // 2
        
        # Define the capture region
        fov_monitor = {"top": top, "left": left, "width": FOV_SIZE, "height": FOV_SIZE}

        # The center of our FOV image is always (FOV_SIZE / 2)
        # We aim relative to this point.
        center_x = FOV_SIZE // 2
        center_y = FOV_SIZE // 2

        print(f"--- FOV Aim Assist Active ({FOV_SIZE}x{FOV_SIZE}) ---")
        print("Hold LEFT CLICK to track. Press 'q' to quit.")

        while True:
            # 1. Capture only the FOV region
            screenshot = sct.grab(fov_monitor)
            frame = np.array(screenshot)
            
            # Drop the Alpha channel (BGRA -> BGR) for YOLO
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            # 2. Detect Objects
            # classes=0 limits detection to "person"
            results = model(frame, classes=0, conf=CONFIDENCE_THRESHOLD, verbose=False)
            boxes = results[0].boxes.xyxy.cpu().numpy()

            # 3. Aiming Logic
            if is_mouse_down() and len(boxes) > 0:
                closest_box = None
                min_dist = float('inf')

                # Find the target closest to the center of the FOV
                for box in boxes:
                    x1, y1, x2, y2 = box
                    
                    # Calculate center of the detected box
                    box_cx = (x1 + x2) / 2
                    box_cy = (y1 + y2) / 2

                    # Distance from the crosshair (center of FOV)
                    dist = np.sqrt((box_cx - center_x)**2 + (box_cy - center_y)**2)

                    if dist < min_dist:
                        min_dist = dist
                        closest_box = (box_cx, box_cy)

                # Move Mouse if target found
                if closest_box:
                    target_x, target_y = closest_box
                    
                    # Calculate how far we need to move
                    diff_x = target_x - center_x
                    diff_y = target_y - center_y
                    
                    # Apply "Headshot" offset
                    diff_y += Y_OFFSET

                    # Move mouse (scaled by sensitivity)
                    move_mouse_relative(diff_x * AIM_SPEED, diff_y * AIM_SPEED)

            # 4. Visualization (Debug Window)
            # We draw the crosshair on the debug window so you can see where it's aiming
            annotated_frame = results[0].plot()
            
            # Draw a green crosshair in the center
            cv2.line(annotated_frame, (center_x, center_y - 10), (center_x, center_y + 10), (0, 255, 0), 2)
            cv2.line(annotated_frame, (center_x - 10, center_y), (center_x + 10, center_y), (0, 255, 0), 2)

            cv2.imshow("FOV Debug (Press 'q' to quit)", annotated_frame)

            # Exit on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()