import os
import math
import pytest

def test_distance_calculation():
    center_x, center_y = 160, 160
    target_x, target_y = 200, 200
    dist = math.sqrt((target_x - center_x)**2 + (target_y - center_y)**2)
    assert round(dist, 2) == 56.57

def test_model_file_exists():
    model_path = "yolov8n.pt"
    assert os.path.exists(model_path), f"Critical Error: {model_path} not found!"
