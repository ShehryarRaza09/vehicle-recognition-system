import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class VehicleRecognitionModel(nn.Module):
    def __init__(self, num_classes=42, pretrained=True):
        super(VehicleRecognitionModel, self).__init__()
        self.backbone = models.resnet50(pretrained=pretrained)
        self.features = nn.Sequential(*list(self.backbone.children())[:-2])
        self.feature_dim = 2048
        self.attention = nn.Sequential(
            nn.Conv2d(self.feature_dim, 512, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(512, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(self.feature_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )
        self.type_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 5)
        )
    
    def forward(self, x):
        features = self.features(x)
        attention_map = self.attention(features)
        attended_features = features * attention_map
        vehicle_class = self.classifier(attended_features)
        vehicle_type = self.type_classifier(attended_features)
        return vehicle_class, vehicle_type
