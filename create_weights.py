import torch
from models.cnn_model import VehicleRecognitionModel
import os
os.makedirs('weights', exist_ok=True)
model = VehicleRecognitionModel(num_classes=42)
torch.save(model.state_dict(), 'weights/best_model.pth')
print('✅ Dummy weights created')
