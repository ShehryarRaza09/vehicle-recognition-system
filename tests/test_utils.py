import pytest
import numpy as np
from utils.image_processor import ImageProcessor
from utils.visualization import Visualizer

def test_image_processor():
    """Test image processing utilities"""
    processor = ImageProcessor()
    
    # Test resize with aspect
    image = np.random.randint(0, 255, (300, 400, 3)).astype('uint8')
    resized = processor.resize_with_aspect(image, (224, 224))
    
    assert resized.shape == (224, 224, 3)

def test_visualizer():
    """Test visualization utilities"""
    visualizer = Visualizer()
    
    # Test drawing detections
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = [{
        'bbox': [100, 100, 200, 200],
        'class_name': 'Car',
        'confidence': 0.9,
        'vehicle_type': 'land'
    }]
    
    result = visualizer.draw_detections(image, detections)
    assert result.shape == image.shape