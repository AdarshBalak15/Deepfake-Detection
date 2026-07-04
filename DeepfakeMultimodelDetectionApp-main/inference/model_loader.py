import torch
import torch.nn as nn
from typing import Dict, Optional
import os
import logging
from datetime import datetime

from models.visual.efficientnet import create_visual_model, load_pretrained_visual_model
from models.audio.audio_encoder import create_audio_model, load_pretrained_audio_model
from models.fusion.transformer_fusion import create_multimodal_model, load_multimodal_model

logger = logging.getLogger(__name__)

class ModelManager:
    """Manages deepfake detection model loading, saving, and caching"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.models = {}
        self.model_configs = {}
    
    def load_model(self, model_type: str, model_path: Optional[str] = None, 
                   config: Optional[Dict] = None) -> nn.Module:
        """
        Load a model based on type and path
        
        Args:
            model_type: Type of model ('visual', 'audio', 'multimodal')
            model_path: Path to model weights
            config: Model configuration
            
        Returns:
            Loaded model
        """
        if model_type == 'visual':
            if model_path and os.path.exists(model_path):
                model = load_pretrained_visual_model(model_path, self.device)
            else:
                model = create_visual_model(device=self.device)
                
        elif model_type == 'audio':
            if model_path and os.path.exists(model_path):
                model = load_pretrained_audio_model(model_path, self.device)
            else:
                model = create_audio_model(device=self.device)
                
        elif model_type == 'multimodal':
            if model_path and os.path.exists(model_path):
                # Load multimodal model
                visual_path = config.get('visual_model_path', '') if config else ''
                audio_path = config.get('audio_model_path', '') if config else ''
                fusion_path = config.get('fusion_model_path', '') if config else ''
                
                model = load_multimodal_model(visual_path, audio_path, fusion_path, self.device)
            else:
                # Create new multimodal model
                visual_model = self.load_model('visual')
                audio_model = self.load_model('audio')
                model = create_multimodal_model(visual_model, audio_model, self.device)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.models[model_type] = model
        logger.info(f"Loaded {model_type} model on {self.device}")
        
        return model
    
    def save_model(self, model_type: str, save_path: str, 
                   additional_info: Optional[Dict] = None) -> None:
        """Save model weights and configuration"""
        if model_type not in self.models:
            raise ValueError(f"Model {model_type} not loaded")
        
        model = self.models[model_type]
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'model_type': model_type,
            'timestamp': datetime.now().isoformat(),
            'device': self.device
        }
        if additional_info:
            checkpoint.update(additional_info)
            
        torch.save(checkpoint, save_path)
        logger.info(f"Saved {model_type} model to {save_path}")
    
    def get_model(self, model_type: str) -> nn.Module:
        """Get loaded model instance"""
        if model_type not in self.models:
            raise ValueError(f"Model {model_type} not loaded")
        return self.models[model_type]
