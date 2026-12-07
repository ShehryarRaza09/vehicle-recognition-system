import cv2
import numpy as np
from ultralytics import YOLO
import random

# A person counts as "riding" a bicycle/motorcycle when at least this fraction
# of their box overlaps it. (A very low value would also hide pedestrians who
# merely walk past a parked bike.)
RIDER_OVERLAP_RATIO = 0.3


class RealVehicleDetector:
    def __init__(self, model_path='yolov8m.pt', confidence=0.15):
        print('Loading YOLO model...')
        # Use medium model for better detection
        self.model = YOLO(model_path)
        self.confidence = confidence
        print('✅ YOLOv8m loaded (better for bikes)')
        
        self.class_colors = {
            'Car': (255, 0, 0),
            'Bus': (0, 255, 0),
            'Truck': (0, 0, 255),
            'Van': (255, 255, 0),
            'Motorcycle': (255, 0, 255),
            'Bicycle': (0, 128, 0),
            'Person': (255, 165, 0),
            'Bird': (0, 206, 209),
            'Cat': (255, 20, 147),
            'Dog': (139, 69, 19),
            'Boat': (255, 128, 255),
            'Ship': (255, 255, 128),
            'Airplane': (192, 0, 192),
            'Helicopter': (0, 192, 192),
            'Train': (0, 128, 128),
        }
        
        self.class_map = {
            0: 'Person', 1: 'Bicycle', 2: 'Car', 3: 'Motorcycle', 
            4: 'Airplane', 5: 'Bus', 6: 'Train', 7: 'Truck',
            8: 'Boat', 14: 'Bird', 15: 'Cat', 16: 'Dog'
        }
        
        self.vehicle_classes = ['Car', 'Bus', 'Truck', 'Van', 'Motorcycle', 'Bicycle', 
                               'Train', 'Boat', 'Ship', 'Airplane', 'Helicopter']
    
    def detect(self, image):
        try:
            # Lower confidence to catch small objects.
            # Ultralytics expects numpy images in BGR order (as read by OpenCV).
            # agnostic_nms: one box per object, even when the model hesitates between
            # classes (e.g. the same vehicle as both "Car" and "Bus")
            results = self.model(image, conf=self.confidence, iou=0.5,
                                 agnostic_nms=True, verbose=False)
            all_detections = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0].cpu().numpy())
                        cls = int(box.cls[0].cpu().numpy())
                        
                        class_name = self.class_map.get(cls, None)
                        if class_name:
                            color = self.class_colors.get(class_name, (128, 128, 128))
                            
                            all_detections.append({
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'class_id': cls,
                                'class_name': class_name,
                                'confidence': conf,
                                'color': color
                            })
            
            all_detections = self._drop_nested(all_detections)

            # SMART FILTER: Remove ONLY People that are ON Bicycles/Motorcycles
            filtered = []
            vehicle_boxes = []
            
            for det in all_detections:
                if det['class_name'] in self.vehicle_classes:
                    vehicle_boxes.append(det)
                    filtered.append(det)
            
            for det in all_detections:
                if det['class_name'] == 'Person':
                    is_on_vehicle = False
                    px1, py1, px2, py2 = det['bbox']
                    person_area = (px2 - px1) * (py2 - py1)
                    
                    for vehicle in vehicle_boxes:
                        if vehicle['class_name'] not in ['Bicycle', 'Motorcycle']:
                            continue
                            
                        vx1, vy1, vx2, vy2 = vehicle['bbox']
                        overlap_x = max(0, min(px2, vx2) - max(px1, vx1))
                        overlap_y = max(0, min(py2, vy2) - max(py1, vy1))
                        overlap_area = overlap_x * overlap_y
                        
                        if person_area > 0 and overlap_area / person_area >= RIDER_OVERLAP_RATIO:
                            is_on_vehicle = True
                            break
                    
                    if not is_on_vehicle:
                        filtered.append(det)
            
            filtered.sort(key=lambda d: d['confidence'], reverse=True)
            return filtered
            
        except Exception as e:
            print(f'Detection error: {e}')
            return []
    
    @staticmethod
    def _drop_nested(detections, ratio=0.7):
        """Drop a box that lies mostly inside a stronger box of the same class.

        NMS keeps a small box inside a big one (their IoU is low), which shows
        up as several nested boxes on one small/far vehicle.
        """
        kept = []
        for det in sorted(detections, key=lambda d: d['confidence'], reverse=True):
            x1, y1, x2, y2 = det['bbox']
            area = max(1, (x2 - x1) * (y2 - y1))
            nested = False
            for k in kept:
                if k['class_name'] != det['class_name']:
                    continue
                kx1, ky1, kx2, ky2 = k['bbox']
                ix = max(0, min(x2, kx2) - max(x1, kx1))
                iy = max(0, min(y2, ky2) - max(y1, ky1))
                k_area = max(1, (kx2 - kx1) * (ky2 - ky1))
                if ix * iy >= ratio * min(area, k_area):
                    nested = True
                    break
            if not nested:
                kept.append(det)
        return kept

    def predict(self, image):
        detections = self.detect(image)
        if not detections:
            return {'predictions': [], 'vehicle_type': 'unknown', 'top_class': None}
        
        # detections are sorted by confidence (highest first)
        vehicle_detections = [d for d in detections if d['class_name'] in self.vehicle_classes]
        predictions = []
        for i, det in enumerate(vehicle_detections[:5]):
            predictions.append({
                'class_id': det['class_id'],   # COCO class id
                'class_name': det['class_name'],
                'confidence': det['confidence'],
                'bbox': det['bbox'],
                'rank': i + 1
            })
        
        return {
            'predictions': predictions,
            'vehicle_type': self.vehicle_type(predictions[0]['class_name']) if predictions else 'unknown',
            # Only vehicles can be the top class (never a person/animal)
            'top_class': predictions[0] if predictions else None,
            'vehicle_count': len(vehicle_detections),
        }

    @staticmethod
    def vehicle_type(class_name):
        if class_name in ('Boat', 'Ship'):
            return 'water'
        if class_name in ('Airplane', 'Helicopter'):
            return 'air'
        return 'land'

    def draw(self, image, detections):
        """Draw detections on a BGR image (in place) and return it."""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            color = det['color']
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            label = f"{det['class_name']} {det['confidence']:.0%}"
            # Filled label background so the text stays readable
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = y1 - 6 if y1 - th - 10 >= 0 else y1 + th + 8
            cv2.rectangle(image, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), color, -1)
            text_color = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
            cv2.putText(image, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, text_color, 2, cv2.LINE_AA)
        return image
