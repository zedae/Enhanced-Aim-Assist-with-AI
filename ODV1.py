import cv2
import numpy as np
import win32api
import win32con
from mss import mss
from ultralytics import YOLO
from abc import ABC, abstractmethod


class BaseInput(ABC):
    @abstractmethod
    def move(self, dx, dy):
        pass

    @abstractmethod
    def is_active(self):
        pass

class WindowsMouse(BaseInput):
    def move(self, dx, dy):
        win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, int(dx), int(dy), 0, 0)

    def is_active(self):
        return win32api.GetAsyncKeyState(0x01) < 0

class ScreenCapturer:
    def __init__(self, fov_size):
        self.fov_size = fov_size
        self.sct = mss()
        monitor = self.sct.monitors[1]
        self.left = (monitor["width"] - fov_size) // 2
        self.top = (monitor["height"] - fov_size) // 2
        self.region = {"top": self.top, "left": self.left, "width": fov_size, "height": fov_size}

    def get_frame(self):
        screenshot = self.sct.grab(self.region)
        frame = np.array(screenshot)
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

class Detector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def find_targets(self, frame, confidence):
        results = self.model(frame, classes=0, conf=confidence, verbose=False)
        return results[0]


class AimAssistEngine:
    def __init__(self, capturer, detector, input_device, speed=0.8, y_offset=-15):
        self.capturer = capturer
        self.detector = detector
        self.input_device = input_device
        self.speed = speed
        self.y_offset = y_offset
        self.center = capturer.fov_size // 2

    def _calculate_distance(self, target_x, target_y):
        return np.sqrt((target_x - self.center)**2 + (target_y - self.center)**2)

    def step(self, confidence=0.55):
        frame = self.capturer.get_frame()
        results = self.detector.find_targets(frame, confidence)
        boxes = results.boxes.xyxy.cpu().numpy()

        if self.input_device.is_active() and len(boxes) > 0:
            closest_box = None
            min_dist = float('inf')

            for box in boxes:
                x1, y1, x2, y2 = box
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                dist = self._calculate_distance(cx, cy)

                if dist < min_dist:
                    min_dist = dist
                    closest_box = (cx, cy)

            if closest_box:
                tx, ty = closest_box
                dx = (tx - self.center) * self.speed
                dy = (ty - self.center + self.y_offset) * self.speed
                self.input_device.move(dx, dy)

        return results.plot()


if __name__ == "__main__":
    capturer = ScreenCapturer(fov_size=320)
    detector = Detector(model_path='yolov8n.pt')
    mouse    = WindowsMouse()
    
    engine   = AimAssistEngine(capturer, detector, mouse, speed=0.8)

    print("---Aim Assist Active ---")
    while True:
        debug_frame = engine.step()
        
        cv2.imshow("Debug View", debug_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
