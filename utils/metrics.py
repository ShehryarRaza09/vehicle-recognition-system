import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from typing import Dict, List, Any
import torch

class MetricsCalculator:
    """Calculate and track various metrics"""
    
    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.correct = 0
        self.total = 0
        self.predictions = []
        self.targets = []
        self.losses = []
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor, 
               loss: float = None):
        """Update metrics with batch results"""
        _, predicted = torch.max(predictions.data, 1)
        self.total += targets.size(0)
        self.correct += (predicted == targets).sum().item()
        
        self.predictions.extend(predicted.cpu().numpy())
        self.targets.extend(targets.cpu().numpy())
        
        if loss is not None:
            self.losses.append(loss)
    
    def get_metrics(self) -> Dict[str, float]:
        """Get all computed metrics"""
        if self.total == 0:
            return {}
        
        y_pred = np.array(self.predictions)
        y_true = np.array(self.targets)
        
        metrics = {
            'accuracy': self.correct / self.total,
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'loss': np.mean(self.losses) if self.losses else 0,
            'num_samples': self.total
        }
        
        return metrics
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix"""
        if not self.predictions:
            return np.zeros((self.num_classes, self.num_classes))
        
        y_pred = np.array(self.predictions)
        y_true = np.array(self.targets)
        
        return confusion_matrix(y_true, y_pred, labels=range(self.num_classes))
    
    def get_classification_report(self) -> Dict:
        """Get detailed classification report"""
        if not self.predictions:
            return {}
        
        y_pred = np.array(self.predictions)
        y_true = np.array(self.targets)
        
        report = classification_report(
            y_true, y_pred, 
            labels=range(self.num_classes),
            output_dict=True,
            zero_division=0
        )
        
        return report