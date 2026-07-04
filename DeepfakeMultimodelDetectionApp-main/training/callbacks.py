import torch
import numpy as np
import os
import logging

logger = logging.getLogger(__name__)

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience"""
    
    def __init__(self, patience: int = 5, delta: float = 0.0, mode: str = 'min'):
        self.patience = patience
        self.delta = delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, val_metric: float) -> bool:
        score = -val_metric if self.mode == 'min' else val_metric
        
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.delta:
            self.counter += 1
            logger.info(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
            
        return self.early_stop

class ModelCheckpoint:
    """Saves the best model during training based on a monitored metric"""
    
    def __init__(self, filepath: str, monitor: str = 'val_loss', mode: str = 'min'):
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.best_value = np.inf if mode == 'min' else -np.inf
        
    def __call__(self, current_value: float, model: torch.nn.Module, epoch: int):
        is_best = (current_value < self.best_value) if self.mode == 'min' else (current_value > self.best_value)
        
        if is_best:
            logger.info(f"Monitored metric {self.monitor} improved from {self.best_value:.4f} to {current_value:.4f}. Saving best model checkpoint.")
            self.best_value = current_value
            os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'metric_value': current_value
            }, self.filepath)
