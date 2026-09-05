import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from pathlib import Path

class Evaluator:
    """Evaluation class for vehicle recognition model"""
    
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()
    
    def evaluate(self, test_loader, class_names=None):
        """
        Comprehensive evaluation on test set
        
        Args:
            test_loader: DataLoader for test set
            class_names: List of class names (optional)
            
        Returns:
            Dictionary with evaluation metrics
        """
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc='Evaluating'):
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs, _ = self.model(images)
                probabilities = torch.softmax(outputs, dim=1)
                _, predictions = torch.max(probabilities, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        all_probabilities = np.array(all_probabilities)
        
        # Calculate metrics
        results = {
            'predictions': all_predictions,
            'targets': all_targets,
            'probabilities': all_probabilities
        }
        
        # Classification report
        if class_names is None:
            class_names = [str(i) for i in range(42)]
        
        results['classification_report'] = classification_report(
            all_targets, all_predictions, 
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )
        
        # Confusion matrix
        results['confusion_matrix'] = confusion_matrix(
            all_targets, all_predictions
        )
        
        # Overall metrics
        accuracy = np.mean(all_predictions == all_targets)
        results['accuracy'] = accuracy
        
        return results
    
    def plot_confusion_matrix(self, confusion_mat, class_names=None, 
                            save_path=None):
        """Plot confusion matrix"""
        if class_names is None:
            class_names = [str(i) for i in range(42)]
        
        plt.figure(figsize=(20, 16))
        sns.heatmap(
            confusion_mat, 
            annot=False,
            xticklabels=class_names,
            yticklabels=class_names,
            cmap='Blues',
            fmt='d'
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        
        plt.show()
    
    def analyze_errors(self, results, class_names=None):
        """
        Analyze misclassifications
        
        Returns:
            Dictionary with error analysis
        """
        predictions = results['predictions']
        targets = results['targets']
        
        misclassified = predictions != targets
        error_indices = np.where(misclassified)[0]
        
        error_analysis = {
            'total_errors': len(error_indices),
            'error_rate': len(error_indices) / len(targets),
            'error_indices': error_indices,
            'predictions': predictions[error_indices],
            'targets': targets[error_indices]
        }
        
        # Most confused classes
        if class_names is None:
            class_names = [str(i) for i in range(42)]
        
        confusion_pairs = []
        for idx in error_indices:
            confusion_pairs.append((class_names[targets[idx]], 
                                   class_names[predictions[idx]]))
        
        error_analysis['confusion_pairs'] = confusion_pairs
        
        return error_analysis