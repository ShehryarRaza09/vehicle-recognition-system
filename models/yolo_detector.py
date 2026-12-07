import cv2
import torch
import numpy as np
from ultralytics import YOLO

class VehicleDetector:
    """
    YOLO-based vehicle detector for localization
    """
    
    def __init__(self, model_path: str = None, confidence: float = 0.5):
        """
        Initialize YOLO detector
        
        Args:
            model_path: Path to YOLO weights
            confidence: Confidence threshold for detections
        """
        # Use YOLOv8 from ultralytics
        self.model = YOLO('yolov8n.pt' if model_path is None else model_path)
        self.confidence = confidence
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Vehicle classes in COCO (the dataset YOLOv8 is trained on).
        # Note: COCO has no helicopter/ship/yacht classes.
        self.vehicle_classes = {
            1: 'Bicycle', 2: 'Car', 3: 'Motorcycle', 4: 'Airplane',
            5: 'Bus', 6: 'Train', 7: 'Truck', 8: 'Boat'
        }
    
    def detect(self, image: np.ndarray):
        """
        Detect vehicles in image
        
        Args:
            image: BGR image
            
        Returns:
            List of detections with bbox, class_id, confidence
        """
        results = self.model(image, conf=self.confidence, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    # Only keep vehicle classes
                    if cls in self.vehicle_classes:
                        detections.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'class_id': cls,
                            'class_name': self.vehicle_classes[cls],
                            'confidence': float(conf)
                        })
        
        return detections
    
    def draw_detections(self, image: np.ndarray, detections: list, 
                        color=(0, 255, 0)) -> np.ndarray:
        """
        Draw bounding boxes and labels on image
        
        Args:
            image: BGR image
            detections: List of detections
            color: Box color
            
        Returns:
            Image with drawn detections
        """
        img_copy = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            
            # Draw box
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{det['class_name']} {det['confidence']:.2f}"
            cv2.putText(img_copy, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return img_copy

class MultiScaleDetector:
    """Enhanced detector with multi-scale processing"""
    
    def __init__(self, detector: VehicleDetector):
        self.detector = detector
        self.scales = [1.0, 0.75, 1.25]
    
    def detect(self, image: np.ndarray):
        """Detect vehicles at multiple scales"""
        all_detections = []
        
        for scale in self.scales:
            if scale != 1.0:
                width = int(image.shape[1] * scale)
                height = int(image.shape[0] * scale)
                scaled_image = cv2.resize(image, (width, height))
            else:
                scaled_image = image
            
            detections = self.detector.detect(scaled_image)
            
            # Scale back detections
            if scale != 1.0:
                for det in detections:
                    det['bbox'] = [int(coord / scale) for coord in det['bbox']]
            
            all_detections.extend(detections)
        
        # Apply NMS to remove duplicates
        return self._apply_nms(all_detections)
    
    def _apply_nms(self, detections: list):
        """Apply Non-Maximum Suppression"""
        if not detections:
            return []
        
        # cv2.dnn.NMSBoxes expects [x, y, width, height], not [x1, y1, x2, y2]
        boxes = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in (d['bbox'] for d in detections)]
        scores = [d['confidence'] for d in detections]
        
        # NMS
        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            self.detector.confidence,
            0.4
        )
        
        if len(indices) > 0:
            indices = np.array(indices).flatten()
            return [detections[i] for i in indices]
        
        return []