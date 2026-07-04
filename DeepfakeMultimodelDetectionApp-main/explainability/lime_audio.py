import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional
from sklearn.linear_model import LinearRegression
import logging

logger = logging.getLogger(__name__)

class RobustLIME:
    """Robust LIME implementation for audio deepfake detection interpretability"""
    
    def __init__(self, model, n_samples: int = 100):
        self.model = model
        self.n_samples = n_samples
    
    def explain_audio(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> Dict[str, Any]:
        """Explain audio features using LIME"""
        try:
            # Convert to numpy
            mel_np = mel_spec.squeeze().detach().cpu().numpy()
            mfcc_np = mfcc.squeeze().detach().cpu().numpy()
            
            # Get original prediction
            with torch.no_grad():
                original_output = self.model.audio_model(mel_spec, mfcc)
                if isinstance(original_output, dict):
                    if 'audio_logits' in original_output:
                        original_pred = original_output['audio_logits']
                    elif 'logits' in original_output:
                        original_pred = original_output['logits']
                    else:
                        original_pred = list(original_output.values())[0]
                else:
                    original_pred = original_output
                    
                original_class = original_pred.argmax(dim=1).item()
                original_confidence = F.softmax(original_pred, dim=1)[0, original_class].item()
            
            # Generate explanations for mel spectrogram
            mel_importance = self._explain_spectrogram(mel_np, 'mel')
            
            # Generate explanations for MFCC
            mfcc_importance = self._explain_spectrogram(mfcc_np, 'mfcc')
            
            return {
                'mel_importance': mel_importance,
                'mfcc_importance': mfcc_importance,
                'original_prediction': {
                    'class': original_class,
                    'confidence': original_confidence,
                    'class_name': 'Deepfake' if original_class == 1 else 'Real'
                }
            }
            
        except Exception as e:
            logger.warning(f"LIME explanation failed: {e}")
            return self._create_dummy_explanation()
    
    def _create_dummy_explanation(self) -> Dict[str, Any]:
        """Create dummy explanation when LIME fails"""
        return {
            'mel_importance': np.zeros(128),
            'mfcc_importance': np.zeros(13),
            'original_prediction': {
                'class': 0,
                'confidence': 0.5,
                'class_name': 'Unknown'
            }
        }
    
    def _explain_spectrogram(self, spectrogram: np.ndarray, feature_type: str) -> np.ndarray:
        """Explain spectrogram features"""
        try:
            # Handle shape mismatch (force it to be 2D)
            if len(spectrogram.shape) == 1:
                spectrogram = spectrogram.reshape(-1, 1)
                
            # Create perturbation mask
            mask = np.random.binomial(1, 0.5, spectrogram.shape)
            
            samples = []
            predictions = []
            
            for _ in range(min(self.n_samples, 100)):  # Limit samples for speed
                perturbed = spectrogram * mask
                
                # Convert back to tensor with batch dimension
                perturbed_tensor = torch.FloatTensor(perturbed).unsqueeze(0)
                
                with torch.no_grad():
                    if feature_type == 'mel':
                        # Use dummy MFCC for mel explanation
                        dummy_mfcc = torch.zeros(1, 13, perturbed_tensor.shape[2]).to(perturbed_tensor.device)
                        output = self.model.audio_model(perturbed_tensor, dummy_mfcc)
                    else:
                        # Use dummy mel for MFCC explanation
                        dummy_mel = torch.zeros(1, 128, perturbed_tensor.shape[2]).to(perturbed_tensor.device)
                        output = self.model.audio_model(dummy_mel, perturbed_tensor)
                    
                    if isinstance(output, dict):
                        pred = output.get('audio_logits', output.get('logits'))
                    else:
                        pred = output
                    
                    pred_prob = F.softmax(pred, dim=1)[0, 1].item()  # Deepfake probability
                
                samples.append(mask.flatten())
                predictions.append(pred_prob)
            
            # Fit linear regression model
            reg = LinearRegression()
            reg.fit(samples, predictions)
            
            importance = reg.coef_.reshape(spectrogram.shape)
            
            # Normalize to [0, 1] range
            if importance.max() > importance.min():
                importance = (importance - importance.min()) / (importance.max() - importance.min())
            
            return importance
            
        except Exception as e:
            logger.warning(f"Spectrogram explanation failed: {e}")
            return np.var(spectrogram, axis=1, keepdims=True).T
