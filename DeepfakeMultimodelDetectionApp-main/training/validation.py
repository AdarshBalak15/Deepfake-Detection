import torch
from torch.utils.data import DataLoader
from typing import Dict, Any

from training.metrics import compute_classification_metrics

def run_validation(model: torch.nn.Module, 
                   dataloader: DataLoader, 
                   criterion: torch.nn.Module, 
                   device: torch.device) -> Dict[str, Any]:
    """Helper validation loop for model auditing"""
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in dataloader:
            frames = batch['frames'].to(device)
            mel = batch['mel_spectrogram'].to(device)
            mfcc = batch['mfcc'].to(device)
            labels = batch['label'].to(device).squeeze(-1)
            
            outputs = model(frames, mel, mfcc)
            logits = outputs['fusion_logits']
            
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            probs = torch.softmax(logits, dim=1)[:, 1]
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    metrics = compute_classification_metrics(all_labels, all_probs)
    metrics['loss'] = total_loss / len(dataloader)
    return metrics
