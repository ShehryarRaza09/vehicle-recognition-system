import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
from pathlib import Path
from utils.logger import Logger
from utils.metrics import MetricsCalculator

class Trainer:
    """Training class for vehicle recognition model"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        config: dict,
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Setup logger
        self.logger = Logger('trainer', 'outputs/logs')
        
        # Setup metrics
        self.num_classes = config.get('num_classes', 42)
        self.train_metrics = MetricsCalculator(self.num_classes)
        self.val_metrics = MetricsCalculator(self.num_classes)
        
        # Setup loss and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.criterion_type = nn.CrossEntropyLoss()
        
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.get('learning_rate', 0.0001),
            weight_decay=config.get('weight_decay', 1e-4)
        )
        
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode='min', 
            factor=0.5, patience=5, verbose=True
        )
        
        # Best validation accuracy
        self.best_val_acc = 0.0
        self.patience_counter = 0
        
        # Checkpoint directory
        self.checkpoint_dir = Path('outputs/checkpoints')
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def train_epoch(self, epoch: int) -> dict:
        """Train one epoch"""
        self.model.train()
        self.train_metrics.reset()
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} Training')
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            vehicle_types = batch['vehicle_type'].to(self.device)
            
            # Forward pass
            class_outputs, type_outputs = self.model(images)
            
            # Calculate losses
            loss_class = self.criterion(class_outputs, labels)
            loss_type = self.criterion_type(type_outputs, vehicle_types)
            loss = loss_class + loss_type
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            self.train_metrics.update(class_outputs, labels, loss.item())
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'acc': self.train_metrics.correct / self.train_metrics.total
            })
        
        return self.train_metrics.get_metrics()
    
    def validate(self) -> dict:
        """Validate the model"""
        self.model.eval()
        self.val_metrics.reset()
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validating'):
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                vehicle_types = batch['vehicle_type'].to(self.device)
                
                class_outputs, type_outputs = self.model(images)
                loss_class = self.criterion(class_outputs, labels)
                loss_type = self.criterion_type(type_outputs, vehicle_types)
                loss = loss_class + loss_type
                
                self.val_metrics.update(class_outputs, labels, loss.item())
        
        return self.val_metrics.get_metrics()
    
    def train(self, epochs: int):
        """Main training loop"""
        self.logger.info(f"Starting training for {epochs} epochs")
        
        for epoch in range(1, epochs + 1):
            # Train
            train_metrics = self.train_epoch(epoch)
            self.logger.log_metrics({f'train_{k}': v for k, v in train_metrics.items()}, epoch)
            
            # Validate
            val_metrics = self.validate()
            self.logger.log_metrics({f'val_{k}': v for k, v in val_metrics.items()}, epoch)
            
            # Update learning rate
            self.scheduler.step(val_metrics.get('loss', 1.0))
            
            # Save best model
            if val_metrics.get('accuracy', 0) > self.best_val_acc:
                self.best_val_acc = val_metrics.get('accuracy', 0)
                self.save_checkpoint(epoch, val_metrics, is_best=True)
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= self.config.get('patience', 10):
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
            
            # Save checkpoint
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, val_metrics)
    
    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        
        if is_best:
            path = self.checkpoint_dir / 'best_model.pth'
        else:
            path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
        
        torch.save(checkpoint, path)
        self.logger.info(f"Checkpoint saved to {path}")