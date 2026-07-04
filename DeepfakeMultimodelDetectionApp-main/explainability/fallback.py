import numpy as np
import torch
from typing import Dict, Any

class FallbackVisualExplainer:
    """Fallback visual explainer that returns uniform or activation-based maps"""
    
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        
    def explain_frame(self, frame: torch.Tensor) -> np.ndarray:
        """Return a uniform baseline visual heatmap"""
        return np.ones(self.target_size, dtype=np.float32) * 0.5

class FallbackAudioExplainer:
    """Fallback audio explainer that returns variance-based importance"""
    
    def explain_audio(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> Dict[str, Any]:
        """Return simple variance-based representations of signals"""
        mel_np = mel_spec.squeeze().cpu().numpy()
        mfcc_np = mfcc.squeeze().cpu().numpy()
        
        mel_var = np.var(mel_np, axis=1, keepdims=True)
        # Tile to match original shape
        mel_importance = np.tile(mel_var, (1, mel_np.shape[1]))
        if mel_importance.max() > mel_importance.min():
            mel_importance = (mel_importance - mel_importance.min()) / (mel_importance.max() - mel_importance.min())
            
        mfcc_var = np.var(mfcc_np, axis=1, keepdims=True)
        mfcc_importance = np.tile(mfcc_var, (1, mfcc_np.shape[1]))
        if mfcc_importance.max() > mfcc_importance.min():
            mfcc_importance = (mfcc_importance - mfcc_importance.min()) / (mfcc_importance.max() - mfcc_importance.min())
            
        return {
            'mel_importance': mel_importance,
            'mfcc_importance': mfcc_importance,
            'original_prediction': {
                'class': 0,
                'confidence': 0.5,
                'class_name': 'Real'
            }
        }
