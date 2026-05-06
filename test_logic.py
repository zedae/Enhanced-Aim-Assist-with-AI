import math

def test_distance_calculation():
    center_x, center_y = 160, 160
    target_x, target_y = 200, 200
    
    #distance calculation
    dist = math.sqrt((target_x - center_x)**2 + (target_y - center_y)**2)
    

    assert round(dist, 2) == 56.57
