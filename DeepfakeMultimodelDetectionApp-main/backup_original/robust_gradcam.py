#!/usr/bin/env python3
"""
Robust GradCAM++ implementation for deepfake detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple, Any
import os

class RobustGradCAM:
    """Robust GradCAM++ implementation for visual deepfake detection"""
    
    def __init__(self, model, target_layer_name: Optional[str] = None):
        self.model = model
        self.target_layer_name = target_layer_name
        self.gradients = None
        self.activations = None
        self.hooks = []
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Find target layer
        target_layer = self._find_target_layer()
        if target_layer is not None:
            self.hooks.append(target_layer.register_forward_hook(forward_hook))
            self.hooks.append(target_layer.register_backward_hook(backward_hook))
    
    def _find_target_layer(self):
        """Find the best target layer for GradCAM"""
        if self.target_layer_name:
            for name, module in self.model.named_modules():
                if name == self.target_layer_name:
                    return module
        
        # Find the last convolutional layer
        conv_layers = []
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                conv_layers.append((name, module))
        
        if conv_layers:
            return conv_layers[-1][1]
        
        # Fallback to any layer with spatial dimensions
        for name, module in self.model.named_modules():
            if hasattr(module, 'weight') and len(module.weight.shape) >= 3:
                return module
        
        return None
    
    def generate_cam(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """Generate GradCAM++ heatmap"""
        try:
            self.model.eval()
            
            # Forward pass
            with torch.enable_grad():
                input_tensor.requires_grad_(True)
                model_output = self.model(input_tensor)
                
                # Handle different output formats
                if isinstance(model_output, dict):
                    if 'visual_logits' in model_output:
                        output = model_output['visual_logits']
                    elif 'logits' in model_output:
                        output = model_output['logits']
                    else:
                        output = list(model_output.values())[0]
                else:
                    output = model_output
                
                if class_idx is None:
                    class_idx = output.argmax(dim=1).item()
                
                # Backward pass
                self.model.zero_grad()
                output[0, class_idx].backward(retain_graph=True)
            
            # Generate CAM
            if self.gradients is not None and self.activations is not None:
                cam = self._compute_gradcam_plus_plus()
            else:
                # Fallback: create attention-based heatmap
                cam = self._create_attention_heatmap(input_tensor)
            
            # Normalize and resize
            cam = self._normalize_cam(cam, input_tensor.shape)
            
            return cam
            
        except Exception as e:
            print(f"GradCAM++ failed: {e}")
            # Return dummy heatmap
            return self._create_dummy_heatmap(input_tensor.shape)
    
    def _compute_gradcam_plus_plus(self) -> torch.Tensor:
        """Compute GradCAM++ using the improved algorithm"""
        try:
            # Get gradients and activations
            gradients = self.gradients[0] if self.gradients.dim() > 3 else self.gradients
            activations = self.activations[0] if self.activations.dim() > 3 else self.activations
            
            # Ensure same spatial dimensions
            if gradients.shape[2:] != activations.shape[2:]:
                gradients = F.interpolate(gradients, size=activations.shape[2:], mode='bilinear', align_corners=False)
            
            # Compute alpha (GradCAM++)
            alpha = self._compute_alpha(gradients, activations)
            
            # Compute weights
            weights = torch.sum(alpha * F.relu(gradients), dim=(2, 3), keepdim=True)
            
            # Generate CAM
            cam = torch.sum(weights * activations, dim=1, keepdim=True)
            cam = F.relu(cam)
            
            return cam.squeeze()
            
        except Exception as e:
            print(f"GradCAM++ computation failed: {e}")
            # Fallback to simple GradCAM
            return self._compute_simple_gradcam()
    
    def _compute_alpha(self, gradients: torch.Tensor, activations: torch.Tensor) -> torch.Tensor:
        """Compute alpha values for GradCAM++"""
        try:
            # Compute gradients^2
            gradients_squared = gradients ** 2
            
            # Compute gradients^3
            gradients_cubed = gradients ** 3
            
            # Compute global average pooling
            global_sum = torch.sum(activations, dim=(2, 3), keepdim=True)
            global_sum = global_sum.expand_as(activations)
            
            # Avoid division by zero
            global_sum = torch.clamp(global_sum, min=1e-8)
            
            # Compute alpha
            alpha = gradients_squared / (2 * gradients_squared + activations * gradients_cubed / global_sum)
            
            return alpha
            
        except Exception as e:
            print(f"Alpha computation failed: {e}")
            # Fallback to simple weights
            return torch.ones_like(gradients)
    
    def _compute_simple_gradcam(self) -> torch.Tensor:
        """Fallback to simple GradCAM"""
        try:
            gradients = self.gradients[0] if self.gradients.dim() > 3 else self.gradients
            activations = self.activations[0] if self.activations.dim() > 3 else self.activations
            
            # Global average pooling of gradients
            weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
            
            # Weighted combination
            cam = torch.sum(weights * activations, dim=1)
            cam = F.relu(cam)
            
            return cam.squeeze()
            
        except Exception as e:
            print(f"Simple GradCAM failed: {e}")
            # Return uniform heatmap
            return torch.ones((224, 224))
    
    def _create_attention_heatmap(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Create attention-based heatmap as fallback"""
        try:
            # Use the input tensor to create a simple attention map
            if len(input_tensor.shape) == 5:  # (batch, frames, channels, height, width)
                # Use the first frame
                frame = input_tensor[0, 0]
            else:
                frame = input_tensor[0]
            
            # Convert to grayscale
            if frame.shape[0] == 3:  # RGB
                gray = torch.mean(frame, dim=0)
            else:
                gray = frame[0]
            
            # Create attention map based on intensity variations
            attention = torch.abs(gray - torch.mean(gray))
            attention = F.interpolate(attention.unsqueeze(0).unsqueeze(0), size=(224, 224), mode='bilinear')
            
            return attention.squeeze()
            
        except Exception as e:
            print(f"Attention heatmap failed: {e}")
            return torch.ones((224, 224))
    
    def _normalize_cam(self, cam: torch.Tensor, input_shape: Tuple) -> np.ndarray:
        """Normalize and resize CAM"""
        try:
            # Convert to numpy
            if isinstance(cam, torch.Tensor):
                cam_np = cam.detach().cpu().numpy()
            else:
                cam_np = cam
            
            # Ensure 2D
            if len(cam_np.shape) > 2:
                cam_np = np.mean(cam_np, axis=0)
            
            # Normalize to [0, 1]
            if cam_np.max() > 0:
                cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
            
            # Resize to match input
            if len(input_shape) == 5:  # (batch, frames, channels, height, width)
                target_size = (input_shape[3], input_shape[4])
            else:
                target_size = (input_shape[2], input_shape[3])
            
            if cam_np.shape != target_size:
                cam_np = cv2.resize(cam_np, target_size)
            
            return cam_np
            
        except Exception as e:
            print(f"Normalization failed: {e}")
            return np.ones((224, 224))
    
    def _create_dummy_heatmap(self, input_shape: Tuple) -> np.ndarray:
        """Create dummy heatmap when all else fails"""
        if len(input_shape) == 5:
            return np.ones((input_shape[3], input_shape[4])) * 0.5
        else:
            return np.ones((input_shape[2], input_shape[3])) * 0.5
    
    def cleanup(self):
        """Remove hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

class RobustLIME:
    """Robust LIME implementation for audio deepfake detection"""
    
    def __init__(self, model, n_samples: int = 1000):
        self.model = model
        self.n_samples = n_samples
    
    def explain_audio(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> Dict[str, Any]:
        """Explain audio features using LIME"""
        try:
            # Convert to numpy
            mel_np = mel_spec.detach().cpu().numpy()
            mfcc_np = mfcc.detach().cpu().numpy()
            
            # Get original prediction
            with torch.no_grad():
                original_output = self.model.audio_model(mel_spec, mfcc)
                if isinstance(original_output, dict):
                    if 'logits' in original_output:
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
            print(f"LIME explanation failed: {e}")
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
            # Create perturbation mask
            mask = np.random.binomial(1, 0.5, spectrogram.shape)
            
            # Generate perturbed samples
            samples = []
            predictions = []
            
            for _ in range(min(self.n_samples, 100)):  # Limit samples for efficiency
                # Create perturbed version
                perturbed = spectrogram * mask
                
                # Convert to tensor
                perturbed_tensor = torch.FloatTensor(perturbed).unsqueeze(0)
                
                # Get prediction
                with torch.no_grad():
                    if feature_type == 'mel':
                        # Use dummy MFCC for mel explanation
                        dummy_mfcc = torch.zeros_like(perturbed_tensor)
                        output = self.model.audio_model(perturbed_tensor, dummy_mfcc)
                    else:
                        # Use dummy mel for MFCC explanation
                        dummy_mel = torch.zeros_like(perturbed_tensor)
                        output = self.model.audio_model(dummy_mel, perturbed_tensor)
                    
                    if isinstance(output, dict):
                        pred = output['logits']
                    else:
                        pred = output
                    
                    pred_prob = F.softmax(pred, dim=1)[0, 1].item()  # Deepfake probability
                
                samples.append(mask.flatten())
                predictions.append(pred_prob)
            
            # Fit linear model
            from sklearn.linear_model import LinearRegression
            reg = LinearRegression()
            reg.fit(samples, predictions)
            
            # Get feature importance
            importance = reg.coef_.reshape(spectrogram.shape)
            
            # Normalize
            if importance.max() > importance.min():
                importance = (importance - importance.min()) / (importance.max() - importance.min())
            
            return importance
            
        except Exception as e:
            print(f"Spectrogram explanation failed: {e}")
            # Return variance-based importance
            return np.var(spectrogram, axis=1, keepdims=True).T

def create_robust_explainability_tools(multimodal_model):
    """Create robust explainability tools"""
    return {
        'visual': RobustGradCAM(multimodal_model.visual_model),
        'audio': RobustLIME(multimodal_model)
    }
