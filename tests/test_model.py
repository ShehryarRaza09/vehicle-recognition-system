import pytest
import torch
import numpy as np
from models.cnn_model import VehicleRecognitionModel

def test_model_forward():
    """Test model forward pass"""
    model = VehicleRecognitionModel(num_classes=42)
    model.eval()
    
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224)
    
    class_output, type_output = model(x)
    
    assert class_output.shape == (batch_size, 42)
    assert type_output.shape == (batch_size, 5)

def test_model_parameters():
    """Test model parameter count"""
    model = VehicleRecognitionModel(num_classes=42)
    params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {params:,}")
    assert params > 0

def test_model_inference():
    """Test model inference"""
    model = VehicleRecognitionModel(num_classes=42)
    model.eval()
    
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        output, _ = model(x)
    
    assert output.shape == (1, 42)