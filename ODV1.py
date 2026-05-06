import cv2
import numpy as np
import win32api
import win32con
from mss import mss
from ultralytics import YOLO
import time

#config
# 320 for 1080p 640 for 4K.
FOV_SIZE = 320 

MODEL_FILE = 'yolov8n.pt'

#settings
CONFIDENCE_THRESHOLD = 0.55  
AIM_SPEED = 0.8             
Y_OFFSET = -15               

#mouse
def is_mouse_down():
    """Checks if the Left Mouse Button (0x01) is being held."""
    return win32api.GetAsyncKeyState(0x01) < 0

def move_mouse_relative(dx, dy):
    """Moves the mouse relative to its current position (essential for 3D games)."""
    
    win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, int(dx), int(dy), 0, 0)


def main():
    
    print(f"Loading {MODEL_FILE}...")
    model = YOLO(MODEL_FILE)

   
    with mss() as sct:
       
        monitor = sct.monitors[1]
        screen_w = monitor["width"]
        screen_h = monitor["height"]

    
        left = (screen_w - FOV_SIZE) // 2
        top  = (screen_h - FOV_SIZE) // 2
        
        
        fov_monitor = {"top": top, "left": left, "width": FOV_SIZE, "height": FOV_SIZE}

        
        center_x = FOV_SIZE // 2
        center_y = FOV_SIZE // 2

        print(f"--- FOV Aim Assist Active ({FOV_SIZE}x{FOV_SIZE}) ---")
        print("Hold LEFT CLICK to track. Press 'q' to quit.")

        while True:
            
            screenshot = sct.grab(fov_monitor)
            frame = np.array(screenshot)
            
            
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            
            results = model(frame, classes=0, conf=CONFIDENCE_THRESHOLD, verbose=False)
            boxes = results[0].boxes.xyxy.cpu().numpy()

            
            if is_mouse_down() and len(boxes) > 0:
                closest_box = None
                min_dist = float('inf')

                
                for box in boxes:
                    x1, y1, x2, y2 = box
                    
                    
                    box_cx = (x1 + x2) / 2
                    box_cy = (y1 + y2) / 2

                    
                    dist = np.sqrt((box_cx - center_x)**2 + (box_cy - center_y)**2)

                    if dist < min_dist:
                        min_dist = dist
                        closest_box = (box_cx, box_cy)

                
                if closest_box:
                    target_x, target_y = closest_box
                    
                    
                    diff_x = target_x - center_x
                    diff_y = target_y - center_y
                    
                    
                    diff_y += Y_OFFSET

                    
                    move_mouse_relative(diff_x * AIM_SPEED, diff_y * AIM_SPEED)

            
            annotated_frame = results[0].plot()
            
           
            cv2.line(annotated_frame, (center_x, center_y - 10), (center_x, center_y + 10), (0, 255, 0), 2)
            cv2.line(annotated_frame, (center_x - 10, center_y), (center_x + 10, center_y), (0, 255, 0), 2)

            cv2.imshow("FOV Debug (Press 'q' to quit)", annotated_frame)

            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
