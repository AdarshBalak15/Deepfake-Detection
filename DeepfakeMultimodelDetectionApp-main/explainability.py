import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Optional, Dict
import os
from lime import lime_image, lime_tabular
from lime.wrappers.scikit_image import SegmentationAlgorithm
import skimage.segmentation as segmentation
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

class GradCAMPlusPlus:
    """GradCAM++ implementation for deepfake detection explainability"""
    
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
            raise ValueError(f"Target layer {self.target_layer} not found")
        
        # Register hooks
        self.hooks.append(target_module.register_forward_hook(forward_hook))
        self.hooks.append(target_module.register_backward_hook(backward_hook))
    
    def generate_cam(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """
        Generate GradCAM++ heatmap
        
        Args:
            input_tensor: Input tensor
            class_idx: Target class index (None for highest confidence class)
            
        Returns:
            cam: GradCAM++ heatmap
        """
        self.model.eval()
        
        # Forward pass
        model_output = self.model(input_tensor)
        
        # Handle different output formats
        if isinstance(model_output, dict):
            # If model returns dictionary, get the logits
            if 'visual_logits' in model_output:
                output = model_output['visual_logits']
            elif 'logits' in model_output:
                output = model_output['logits']
            else:
                # Use first tensor value
                output = list(model_output.values())[0]
        else:
            output = model_output
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        output[0, class_idx].backward(retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Ensure we have the right dimensions
        if gradients.dim() == 4:  # (1, C, H, W)
            gradients = gradients.squeeze(0)
        if activations.dim() == 4:  # (1, C, H, W)
            activations = activations.squeeze(0)
        
        # GradCAM++ computation
        alpha = self._compute_alpha(gradients, activations)
        
        # Handle different tensor dimensions for weights computation
        if gradients.dim() == 3:  # (C, H, W)
            weights = torch.sum(alpha * F.relu(gradients), dim=(1, 2))  # (C,)
        elif gradients.dim() == 2:  # (C, H) or (H, W)
            weights = torch.sum(alpha * F.relu(gradients), dim=1)  # (C,) or (H,)
        else:
            weights = alpha * F.relu(gradients)  # Fallback
        
        # Generate CAM
        if activations.dim() == 3:  # (C, H, W)
            cam = torch.sum(weights[:, None, None] * activations, dim=0)
        elif activations.dim() == 2:  # (C, H) or (H, W)
            cam = torch.sum(weights[:, None] * activations, dim=0)
        else:
            cam = weights * activations  # Fallback
        
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / cam.max()
        
        return cam.cpu().numpy()
    
    def _compute_alpha(self, gradients: torch.Tensor, activations: torch.Tensor) -> torch.Tensor:
        """Compute alpha coefficients for GradCAM++"""
        # First-order gradients
        first_order = gradients
        
        # Second-order gradients
        second_order = gradients * gradients
        
        # Third-order gradients
        third_order = second_order * gradients
        
        # Compute alpha with proper dimension handling
        alpha_num = second_order
        
        # Handle different tensor dimensions for the sum operation
        if activations.dim() == 3:  # (C, H, W)
            sum_dims = (1, 2)
            keepdim = True
        elif activations.dim() == 2:  # (C, H) or (H, W)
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
        
        alpha = alpha_num / alpha_denom
        
        return alpha
    
    def remove_hooks(self):
        """Remove registered hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

class VisualExplainability:
    """Visual explainability for deepfake detection"""
    
    def __init__(self, model: nn.Module):
        self.model = model
        # Try different possible target layers
        possible_layers = [
            'visual_encoder.backbone.global_pool',
            'visual_encoder.backbone.classifier',
            'visual_encoder.backbone.head.global_pool',
            'backbone.global_pool',
            'backbone.classifier'
        ]
        
        target_layer = None
        for layer_name in possible_layers:
            try:
                # Test if layer exists
                for name, module in model.named_modules():
                    if name == layer_name:
                        target_layer = layer_name
                        break
                if target_layer:
                    break
            except:
                continue
        
        if target_layer is None:
            # Use the last conv layer as fallback
            target_layer = 'visual_encoder.backbone.blocks.6'
        
        self.gradcam = GradCAMPlusPlus(model, target_layer)
    
    def explain_frame(self, frame: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """
        Generate explanation for a single frame
        
        Args:
            frame: Single frame tensor (1, C, H, W)
            class_idx: Target class index
            
        Returns:
            heatmap: GradCAM++ heatmap
        """
        # Add batch dimension if needed
        if frame.dim() == 3:
            frame = frame.unsqueeze(0)
        
        # Generate heatmap
        heatmap = self.gradcam.generate_cam(frame, class_idx)
        
        return heatmap
    
    def explain_video_frames(self, frames: torch.Tensor, 
                            class_idx: Optional[int] = None,
                            frame_indices: Optional[List[int]] = None) -> Dict[int, np.ndarray]:
        """
        Generate explanations for multiple video frames
        
        Args:
            frames: Video frames tensor (batch_size, num_frames, C, H, W)
            class_idx: Target class index
            frame_indices: Specific frame indices to explain
            
        Returns:
            explanations: Dictionary mapping frame indices to heatmaps
        """
        explanations = {}
        
        if frame_indices is None:
            # Explain every 10th frame
            frame_indices = list(range(0, frames.size(1), 10))
        
        for frame_idx in frame_indices:
            frame = frames[0, frame_idx]  # Get first batch, specific frame
            heatmap = self.explain_frame(frame.unsqueeze(0), class_idx)
            explanations[frame_idx] = heatmap
        
        return explanations
    
    def visualize_explanations(self, frames: torch.Tensor, 
                             explanations: Dict[int, np.ndarray],
                             save_path: Optional[str] = None) -> None:
        """
        Visualize explanations overlaid on frames
        
        Args:
            frames: Original frames
            explanations: Explanation heatmaps
            save_path: Path to save visualization
        """
        num_explanations = len(explanations)
        cols = min(4, num_explanations)
        rows = (num_explanations + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
        if rows == 1:
            axes = [axes] if cols == 1 else axes
        else:
            axes = axes.flatten()
        
        for i, (frame_idx, heatmap) in enumerate(explanations.items()):
            if i >= len(axes):
                break
            
            # Get original frame
            frame = frames[0, frame_idx].permute(1, 2, 0).cpu().numpy()
            frame = (frame * 255).astype(np.uint8)
            
            # Resize heatmap to match frame
            heatmap_resized = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]))
            
            # Create overlay
            overlay = self._create_overlay(frame, heatmap_resized)
            
            axes[i].imshow(overlay)
            axes[i].set_title(f'Frame {frame_idx}')
            axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(len(explanations), len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def _create_overlay(self, frame: np.ndarray, heatmap: np.ndarray, 
                       alpha: float = 0.4) -> np.ndarray:
        """Create overlay of heatmap on frame"""
        # Normalize heatmap to 0-255
        heatmap_norm = (heatmap * 255).astype(np.uint8)
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Blend with original frame
        overlay = cv2.addWeighted(frame, 1 - alpha, heatmap_colored, alpha, 0)
        
        return overlay

class AudioExplainability:
    """Audio explainability using LIME"""
    
    def __init__(self, model: nn.Module):
        self.model = model
    
    def explain_audio_features(self, mel_spec: torch.Tensor, 
                              mfcc: torch.Tensor,
                              class_idx: Optional[int] = None) -> Dict[str, np.ndarray]:
        """
        Explain audio features using LIME
        
        Args:
            mel_spec: Mel spectrogram
            mfcc: MFCC features
            class_idx: Target class index
            
        Returns:
            explanations: Dictionary containing feature importance
        """
        # Flatten features for LIME
        mel_flat = mel_spec.flatten().cpu().numpy()
        mfcc_flat = mfcc.flatten().cpu().numpy()
        
        # Combine features
        combined_features = np.concatenate([mel_flat, mfcc_flat])
        
        # Create LIME explainer
        explainer = lime_tabular.LimeTabularExplainer(
            np.random.random((100, len(combined_features))),
            feature_names=[f'mel_{i}' for i in range(len(mel_flat))] + 
                          [f'mfcc_{i}' for i in range(len(mfcc_flat))],
            mode='classification'
        )
        
        # Define prediction function
        def predict_fn(x):
            predictions = []
            for instance in x:
                # Reshape back to original shape
                mel_reshaped = instance[:len(mel_flat)].reshape(mel_spec.shape[1:])
                mfcc_reshaped = instance[len(mel_flat):].reshape(mfcc.shape[1:])
                
                # Convert to tensor
                mel_tensor = torch.FloatTensor(mel_reshaped).unsqueeze(0)
                mfcc_tensor = torch.FloatTensor(mfcc_reshaped).unsqueeze(0)
                
                # Get prediction
                with torch.no_grad():
                    model_output = self.model(mel_tensor, mfcc_tensor)
                    
                    # Handle different output formats
                    if isinstance(model_output, dict):
                        if 'audio_logits' in model_output:
                            logits = model_output['audio_logits']
                        elif 'logits' in model_output:
                            logits = model_output['logits']
                        else:
                            logits = list(model_output.values())[0]
                    else:
                        logits = model_output
                    
                    pred = F.softmax(logits, dim=1)
                    predictions.append(pred.cpu().numpy())
            
            return np.vstack(predictions)
        
        # Generate explanation
        explanation = explainer.explain_instance(
            combined_features,
            predict_fn,
            num_features=50,
            top_labels=2
        )
        
        # Extract feature importance
        mel_importance = explanation.as_list()[:len(mel_flat)]
        mfcc_importance = explanation.as_list()[len(mel_flat):]
        
        return {
            'mel_importance': mel_importance,
            'mfcc_importance': mfcc_importance,
            'explanation': explanation
        }
    
    def visualize_audio_explanations(self, mel_spec: torch.Tensor, 
                                   mfcc: torch.Tensor,
                                   explanations: Dict[str, np.ndarray],
                                   save_path: Optional[str] = None) -> None:
        """
        Visualize audio explanations
        
        Args:
            mel_spec: Mel spectrogram
            mfcc: MFCC features
            explanations: Explanation results
            save_path: Path to save visualization
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Plot original mel spectrogram
        axes[0, 0].imshow(mel_spec.squeeze().cpu().numpy(), aspect='auto', origin='lower')
        axes[0, 0].set_title('Original Mel Spectrogram')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Mel Bins')
        
        # Plot original MFCC
        axes[0, 1].imshow(mfcc.squeeze().cpu().numpy(), aspect='auto', origin='lower')
        axes[0, 1].set_title('Original MFCC')
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('MFCC Coefficients')
        
        # Plot feature importance
        mel_importance = [abs(imp[1]) for imp in explanations['mel_importance']]
        mfcc_importance = [abs(imp[1]) for imp in explanations['mfcc_importance']]
        
        axes[1, 0].bar(range(len(mel_importance)), mel_importance)
        axes[1, 0].set_title('Mel Spectrogram Feature Importance')
        axes[1, 0].set_xlabel('Feature Index')
        axes[1, 0].set_ylabel('Importance')
        
        axes[1, 1].bar(range(len(mfcc_importance)), mfcc_importance)
        axes[1, 1].set_title('MFCC Feature Importance')
        axes[1, 1].set_xlabel('Feature Index')
        axes[1, 1].set_ylabel('Importance')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

class MultimodalExplainability:
    """Complete multimodal explainability"""
    
    def __init__(self, multimodal_model):
        self.multimodal_model = multimodal_model
        self.visual_explainer = VisualExplainability(multimodal_model.visual_model)
        self.audio_explainer = AudioExplainability(multimodal_model.audio_model)
    
    def explain_prediction(self, frames: torch.Tensor, 
                          mel_spec: torch.Tensor, 
                          mfcc: torch.Tensor,
                          class_idx: Optional[int] = None,
                          save_dir: Optional[str] = None) -> Dict[str, any]:
        """
        Generate complete multimodal explanation
        
        Args:
            frames: Video frames
            mel_spec: Mel spectrogram
            mfcc: MFCC features
            class_idx: Target class index
            save_dir: Directory to save explanations
            
        Returns:
            explanations: Complete explanation results
        """
        explanations = {}
        
        # Get model prediction
        with torch.no_grad():
            prediction = self.multimodal_model.predict(frames, mel_spec, mfcc)
            predicted_class = prediction.argmax(dim=1).item()
            confidence = prediction[0, predicted_class].item()
        
        if class_idx is None:
            class_idx = predicted_class
        
        # Visual explanations
        try:
            visual_explanations = self.visual_explainer.explain_video_frames(
                frames, class_idx
            )
            explanations['visual'] = visual_explanations
        except Exception as e:
            print(f"Visual explanation failed: {e}")
            explanations['visual'] = None
        
        # Audio explanations
        try:
            audio_explanations = self.audio_explainer.explain_audio_features(
                mel_spec, mfcc, class_idx
            )
            explanations['audio'] = audio_explanations
        except Exception as e:
            print(f"Audio explanation failed: {e}")
            explanations['audio'] = None
        
        # Prediction info
        explanations['prediction'] = {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'class_name': 'Deepfake' if predicted_class == 1 else 'Real'
        }
        
        # Save visualizations if requested
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            
            # Save visual explanations
            visual_path = os.path.join(save_dir, 'visual_explanations.png')
            self.visual_explainer.visualize_explanations(
                frames, visual_explanations, visual_path
            )
            
            # Save audio explanations
            audio_path = os.path.join(save_dir, 'audio_explanations.png')
            self.audio_explainer.visualize_audio_explanations(
                mel_spec, mfcc, audio_explanations, audio_path
            )
        
        return explanations

def create_explainability_tools(multimodal_model) -> MultimodalExplainability:
    """Create explainability tools for multimodal model"""
    return MultimodalExplainability(multimodal_model)
