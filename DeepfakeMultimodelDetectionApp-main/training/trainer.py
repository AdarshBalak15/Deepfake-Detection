import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional
import logging
from tqdm import tqdm
import numpy as np

from training.metrics import compute_classification_metrics

logger = logging.getLogger(__name__)

class Trainer:
    """Trainer class orchestrating multimodal deepfake detection models optimization"""
    
    def __init__(self, 
                 model: nn.Module, 
                 optimizer: torch.optim.Optimizer, 
                 criterion: nn.Module, 
                 device: torch.device):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        
    def train_epoch(self, dataloader: DataLoader) -> float:
        """Runs a single training epoch"""
        self.model.train()
        total_loss = 0.0
        
        for batch in tqdm(dataloader, desc="Training Batch"):
            frames = batch['frames'].to(self.device)
            mel = batch['mel_spectrogram'].to(self.device)
            mfcc = batch['mfcc'].to(self.device)
            labels = batch['label'].to(self.device).squeeze(-1)
            
            self.optimizer.zero_grad()
            outputs = self.model(frames, mel, mfcc)
            
            # Multimodal fusion classification logits
            logits = outputs['fusion_logits']
            
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
        return total_loss / len(dataloader)
        
    def validate(self, dataloader: DataLoader) -> Dict[str, Any]:
        """Evaluates model on validation loader"""
        self.model.eval()
        total_loss = 0.0
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation Batch"):
                frames = batch['frames'].to(self.device)
                mel = batch['mel_spectrogram'].to(self.device)
                mfcc = batch['mfcc'].to(self.device)
                labels = batch['label'].to(self.device).squeeze(-1)
                
                outputs = self.model(frames, mel, mfcc)
                logits = outputs['fusion_logits']
                
                loss = self.criterion(logits, labels)
                total_loss += loss.item()
                
                probs = torch.softmax(logits, dim=1)[:, 1]  # deepfake class probability
                
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                
        # Compute summary classification metrics
        metrics = compute_classification_metrics(np.array(all_labels), np.array(all_probs))
        metrics['loss'] = total_loss / len(dataloader)
        
        return metrics
