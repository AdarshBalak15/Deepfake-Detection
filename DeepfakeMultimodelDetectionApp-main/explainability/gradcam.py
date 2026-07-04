import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class GradCAMPlusPlus:
    """Standard GradCAM++ implementation for deepfake detection explainability"""
    
    def __init__(self, model: nn.Module, target_layer: str):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Find target layer
        target_module = None
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                target_module = module
                break
        
        if target_module is None:
            # Fallback: look for backbone classifier or pool
            for name, module in self.model.named_modules():
                if 'global_pool' in name or 'classifier' in name:
                    target_module = module
                    break
        
        if target_module is not None:
            self.hooks.append(target_module.register_forward_hook(forward_hook))
            self.hooks.append(target_module.register_backward_hook(backward_hook))
    
    def generate_cam(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """Generate GradCAM++ heatmap"""
        try:
            self.model.eval()
            model_output = self.model(input_tensor)
            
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
            
            self.model.zero_grad()
            output[0, class_idx].backward(retain_graph=True)
            
            gradients = self.gradients[0]
            activations = self.activations[0]
            
            if gradients.dim() == 4:
                gradients = gradients.squeeze(0)
            if activations.dim() == 4:
                activations = activations.squeeze(0)
            
            alpha = self._compute_alpha(gradients, activations)
            
            if gradients.dim() == 3:
                weights = torch.sum(alpha * F.relu(gradients), dim=(1, 2))
            elif gradients.dim() == 2:
                weights = torch.sum(alpha * F.relu(gradients), dim=1)
            else:
                weights = alpha * F.relu(gradients)
            
            if activations.dim() == 3:
                cam = torch.sum(weights[:, None, None] * activations, dim=0)
            elif activations.dim() == 2:
                cam = torch.sum(weights[:, None] * activations, dim=0)
            else:
                cam = weights * activations
            
            cam = F.relu(cam)
            
            # Normalize
            if cam.max() > 0:
                cam = cam - cam.min()
                cam = cam / cam.max()
            
            return cam.cpu().numpy()
        except Exception as e:
            logger.warning(f"GradCAMPlusPlus failed: {e}")
            return np.ones((224, 224), dtype=np.float32) * 0.5
            
    def _compute_alpha(self, gradients: torch.Tensor, activations: torch.Tensor) -> torch.Tensor:
        first_order = gradients
        second_order = gradients * gradients
        third_order = second_order * gradients
        
        alpha_num = second_order
        
        if activations.dim() == 3:
            sum_dims = (1, 2)
            keepdim = True
        elif activations.dim() == 2:
            sum_dims = 1
            keepdim = True
        else:
            sum_dims = None
            keepdim = False
            
        if sum_dims is not None:
            alpha_denom = 2 * second_order + torch.sum(activations * third_order, dim=sum_dims, keepdim=keepdim)
        else:
            alpha_denom = 2 * second_order + activations * third_order
            
        alpha_denom = torch.where(alpha_denom != 0, alpha_denom, torch.ones_like(alpha_denom))
        return alpha_num / alpha_denom
        
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


class RobustGradCAM:
    """Robust GradCAM++ implementation with more target layers search and fallback methods"""
    
    def __init__(self, model, target_layer_name: Optional[str] = None):
        self.model = model
        self.target_layer_name = target_layer_name
        self.gradients = None
        self.activations = None
        self.hooks = []
        
        self._register_hooks()
    
    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        target_layer = self._find_target_layer()
        if target_layer is not None:
            self.hooks.append(target_layer.register_forward_hook(forward_hook))
            self.hooks.append(target_layer.register_backward_hook(backward_hook))
            logger.info(f"Successfully registered hooks on layer: {target_layer}")
            
    def _find_target_layer(self):
        if self.target_layer_name:
            for name, module in self.model.named_modules():
                if name == self.target_layer_name:
                    return module
                    
        # Search backward for convolution layer
        conv_layers = []
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                conv_layers.append((name, module))
        if conv_layers:
            return conv_layers[-1][1]
            
        # Fallback to any layer with weights
        for name, module in self.model.named_modules():
            if hasattr(module, 'weight') and len(module.weight.shape) >= 3:
                return module
        return None
        
    def generate_cam(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        try:
            self.model.eval()
            
            with torch.enable_grad():
                input_tensor.requires_grad_(True)
                model_output = self.model(input_tensor)
                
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
                    
                self.model.zero_grad()
                output[0, class_idx].backward(retain_graph=True)
                
            if self.gradients is not None and self.activations is not None:
                cam = self._compute_gradcam_plus_plus()
            else:
                cam = self._create_attention_heatmap(input_tensor)
                
            cam = self._normalize_cam(cam, input_tensor.shape)
            return cam
        except Exception as e:
            logger.warning(f"RobustGradCAM failed: {e}")
            return self._create_dummy_heatmap(input_tensor.shape)
            
    def _compute_gradcam_plus_plus(self) -> torch.Tensor:
        try:
            gradients = self.gradients
            activations = self.activations
            
            if gradients.dim() == 5:
                # Average across frames dimension
                gradients = torch.mean(gradients, dim=1)
                activations = torch.mean(activations, dim=1)
            elif gradients.dim() == 3:
                # Add batch dimension to keep it 4D
                gradients = gradients.unsqueeze(0)
                activations = activations.unsqueeze(0)
                
            if gradients.shape[2:] != activations.shape[2:]:
                gradients = F.interpolate(gradients, size=activations.shape[2:], mode='bilinear', align_corners=False)
                
            alpha = self._compute_alpha(gradients, activations)
            weights = torch.sum(alpha * F.relu(gradients), dim=(2, 3), keepdim=True)
            
            cam = torch.sum(weights * activations, dim=1, keepdim=True)
            cam = F.relu(cam)
            return cam.squeeze()
        except Exception as e:
            logger.warning(f"GradCAM++ computation failed: {e}")
            return self._compute_simple_gradcam()
            
    def _compute_simple_gradcam(self) -> torch.Tensor:
        gradients = self.gradients
        activations = self.activations
        
        if gradients.dim() == 5:
            gradients = torch.mean(gradients, dim=1)
            activations = torch.mean(activations, dim=1)
        elif gradients.dim() == 3:
            gradients = gradients.unsqueeze(0)
            activations = activations.unsqueeze(0)
            
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        return F.relu(cam).squeeze()
        
    def _compute_alpha(self, gradients: torch.Tensor, activations: torch.Tensor) -> torch.Tensor:
        gradients_squared = gradients ** 2
        gradients_cubed = gradients ** 3
        
        global_sum = torch.sum(activations, dim=(2, 3), keepdim=True)
        global_sum = global_sum.expand_as(activations)
        global_sum = torch.clamp(global_sum, min=1e-8)
        
        alpha_num = gradients_squared
        alpha_denom = 2 * gradients_squared + activations * gradients_cubed / global_sum
        alpha_denom = torch.clamp(alpha_denom, min=1e-8)
        
        return alpha_num / alpha_denom
        
    def _create_attention_heatmap(self, input_tensor: torch.Tensor) -> torch.Tensor:
        # Simple activation-based attention map if gradients are missing
        if input_tensor.dim() == 5:
            attention = torch.mean(input_tensor, dim=(0, 1, 2))
        elif input_tensor.dim() == 4:
            attention = torch.mean(input_tensor, dim=(0, 1))
        else:
            attention = torch.mean(input_tensor, dim=0)
        return attention
        
    def _normalize_cam(self, cam: torch.Tensor, input_shape: Tuple[int, ...]) -> np.ndarray:
        if isinstance(cam, torch.Tensor):
            cam = cam.squeeze().detach().cpu().numpy()
            
        # Ensure 2D
        if len(cam.shape) == 3:
            cam = np.mean(cam, axis=0)
            
        if cam.max() > 0:
            cam = cam - cam.min()
            cam = cam / cam.max()
        else:
            cam = np.ones_like(cam) * 0.5
            
        target_h, target_w = input_shape[-2:]
        if cam.shape != (target_h, target_w):
            cam = cv2.resize(cam, (target_w, target_h))
            
        return cam
        
    def _create_dummy_heatmap(self, input_shape: Tuple[int, ...]) -> np.ndarray:
        target_h, target_w = input_shape[-2:]
        return np.ones((target_h, target_w), dtype=np.float32) * 0.5
        
    def cleanup(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

