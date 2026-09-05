import torch
from .cnn_model import VehicleRecognitionModel

class ModelFactory:
    @staticmethod
    def create_model(model_type='cnn', num_classes=42, **kwargs):
        if model_type == 'cnn':
            return VehicleRecognitionModel(num_classes, **kwargs)
        raise ValueError(f"Unknown model type: {model_type}")
    
    @staticmethod
    def load_model(model_path, model_type='cnn', num_classes=42, device='cpu'):
        model = ModelFactory.create_model(model_type, num_classes)
        if torch.cuda.is_available() and device == 'cuda':
            model.load_state_dict(torch.load(model_path))
        else:
            model.load_state_dict(torch.load(model_path, map_location='cpu'))
        model.to(device)
        model.eval()
        return model
