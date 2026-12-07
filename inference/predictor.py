import torch
import numpy as np
from PIL import Image
import cv2
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from utils.image_processor import ImageProcessor

class Predictor:
    """Classifier inference for a trained VehicleRecognitionModel.

    class_names: {class_id: name} mapping used when the model was trained.
    """
    def __init__(self, model, device='cpu', confidence_threshold=0.5, class_names=None):
        self.model = model.to(device)
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.model.eval()
        self.image_processor = ImageProcessor()
        self.class_names = class_names or {}
    
    def predict_image(self, image):
        if isinstance(image, str):
            image = cv2.imread(image)
            if image is None:
                return {'error': 'Could not load image'}
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image)
        input_tensor = self.image_processor.transform(pil_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            class_outputs, type_outputs = self.model(input_tensor)
            probabilities = torch.softmax(class_outputs, dim=1)
            type_probabilities = torch.softmax(type_outputs, dim=1)
        top_probs, top_indices = torch.topk(probabilities, k=5, dim=1)
        top_probs = top_probs.cpu().numpy()[0]
        top_indices = top_indices.cpu().numpy()[0]
        predictions = []
        for i, (class_id, prob) in enumerate(zip(top_indices, top_probs)):
            if prob >= self.confidence_threshold:
                predictions.append({
                    'class_id': int(class_id),
                    'class_name': self.class_names.get(int(class_id), 'Unknown'),
                    'confidence': float(prob),
                    'rank': i + 1
                })
        type_id = torch.argmax(type_probabilities, dim=1).item()
        type_names = ['land', 'water', 'air', 'space', 'construction']
        vehicle_type = type_names[type_id] if type_id < len(type_names) else 'unknown'
        return {
            'predictions': predictions,
            'vehicle_type': vehicle_type,
            'top_class': predictions[0] if predictions else None
        }
