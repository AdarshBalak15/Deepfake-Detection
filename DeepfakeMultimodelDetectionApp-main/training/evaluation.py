import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, List

class ModelEvaluator:
    """Evaluates and inspects individual component models and combined output shapes"""
    
    def __init__(self, multimodal_model: nn.Module, device: torch.device):
        self.multimodal_model = multimodal_model
        self.device = device
        
    def evaluate_pipeline_shapes(self, 
                                 sample_frames: torch.Tensor, 
                                 sample_mel: torch.Tensor, 
                                 sample_mfcc: torch.Tensor) -> Dict[str, Any]:
        """Inspects network layer activation shapes for debugging"""
        self.multimodal_model.eval()
        results = {}
        
        with torch.no_grad():
            frames = sample_frames.to(self.device)
            mel = sample_mel.to(self.device)
            mfcc = sample_mfcc.to(self.device)
            
            # Forward pass
            outputs = self.multimodal_model(frames, mel, mfcc)
            
            results['visual_features_shape'] = list(outputs['visual_features'].shape)
            results['audio_features_shape'] = list(outputs['audio_features'].shape)
            results['fused_features_shape'] = list(outputs['fused_features'].shape)
            results['fusion_logits'] = outputs['fusion_logits'].cpu().numpy().tolist()
            
        return results
