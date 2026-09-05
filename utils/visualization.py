import cv2
import numpy as np

class Visualizer:
    def __init__(self):
        self.type_colors = {
            'land': (0, 255, 0),
            'water': (0, 0, 255),
            'air': (255, 0, 0),
            'space': (255, 255, 0),
            'construction': (255, 0, 255)
        }
    
    def draw_detections(self, image, detections):
        img_copy = image.copy()
        for det in detections:
            bbox = det.get('bbox', [0, 0, 100, 100])
            x1, y1, x2, y2 = bbox
            vehicle_type = det.get('vehicle_type', 'land')
            color = self.type_colors.get(vehicle_type, (0, 255, 0))
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)
            if 'class_name' in det:
                cv2.putText(img_copy, det['class_name'], (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return img_copy
