import pytest
from ODV1 import AimAssistEngine

class MockCapturer:
    def __init__(self): self.fov_size = 320

class MockDetector: pass
class MockInput: pass

def test_aim_distance_calculation():
    engine = AimAssistEngine(MockCapturer(), MockDetector(), MockInput())
    
    engine.center = 160 
    
    result = engine._calculate_distance(200, 200)
    
    assert round(result, 2) == 56.57
