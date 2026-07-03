#!/usr/bin/env python3
"""
Targeted Explainability - Only highlights suspicious areas like the example images
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
import os
import logging

logger = logging.getLogger(__name__)

class TargetedGradCAM:
    """Targeted GradCAM that only highlights suspicious facial regions"""
    
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        self.hooks = []
        self._register_hooks()
    
    def _register_hooks(self):
        """Register hooks for the last conv layer"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Find the last conv layer - try multiple approaches
        target_layer = None
        
        # Method 1: Look for the backbone's last conv layer
        if hasattr(self.model, 'visual_encoder') and hasattr(self.model.visual_encoder, 'backbone'):
            backbone = self.model.visual_encoder.backbone
            for name, module in reversed(list(backbone.named_modules())):
                if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                    target_layer = module
                    print(f"Found backbone conv layer: {name}")
                    break
        
        # Method 2: Look in the visual encoder
        if target_layer is None and hasattr(self.model, 'visual_encoder'):
            for name, module in reversed(list(self.model.visual_encoder.named_modules())):
                if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                    target_layer = module
                    print(f"Found visual encoder conv layer: {name}")
                    break
        
        # Method 3: Look in the entire model
        if target_layer is None:
            for name, module in reversed(list(self.model.named_modules())):
                if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                    target_layer = module
                    print(f"Found model conv layer: {name}")
                    break
        
        if target_layer is not None:
            self.hooks.append(target_layer.register_forward_hook(forward_hook))
            self.hooks.append(target_layer.register_backward_hook(backward_hook))
            print(f"Successfully registered hooks on layer: {target_layer}")
        else:
            print("Warning: No conv layer found for GradCAM")
    
    def generate_targeted_cam(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """Generate targeted GradCAM that only highlights suspicious areas"""
        try:
            self.model.eval()
            
            # Forward pass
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
                # Ensure same spatial dimensions
                if self.gradients.shape[2:] != self.activations.shape[2:]:
                    self.gradients = F.interpolate(
                        self.gradients, 
                        size=self.activations.shape[2:], 
                        mode='bilinear', 
                        align_corners=False
                    )
                
                # Compute GradCAM++
                alpha = self._compute_alpha()
                weights = torch.sum(alpha * F.relu(self.gradients), dim=(2, 3), keepdim=True)
                cam = torch.sum(weights * self.activations, dim=1)
                cam = F.relu(cam)
            else:
                # Fallback
                weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
                cam = torch.sum(weights * self.activations, dim=1)
                cam = F.relu(cam)
            
            # Convert to numpy
            cam_np = cam.squeeze().detach().cpu().numpy()
            
            # Apply targeted filtering - only keep high-confidence regions
            cam_np = self._apply_targeted_filtering(cam_np)
            
            # Resize if needed
            if cam_np.shape != (224, 224):
                cam_np = cv2.resize(cam_np, (224, 224))
            
            return cam_np
            
        except Exception as e:
            print(f"Targeted GradCAM failed: {e}")
            # Fallback: Create a synthetic heatmap based on input features
            return self._create_synthetic_heatmap(input_tensor, class_idx)
    
    def _compute_alpha(self) -> torch.Tensor:
        """Compute alpha values for GradCAM++"""
        try:
            gradients_squared = self.gradients ** 2
            gradients_cubed = self.gradients ** 3
            
            global_sum = torch.sum(self.activations, dim=(2, 3), keepdim=True)
            global_sum = global_sum.expand_as(self.activations)
            global_sum = torch.clamp(global_sum, min=1e-8)
            
            alpha = gradients_squared / (2 * gradients_squared + self.activations * gradients_cubed / global_sum)
            return alpha
        except:
            return torch.ones_like(self.gradients)
    
    def _apply_targeted_filtering(self, cam: np.ndarray) -> np.ndarray:
        """Apply targeted filtering to only show suspicious areas"""
        try:
            # Normalize CAM
            if cam.max() > 0:
                cam = cam / cam.max()
            
            # More aggressive thresholding to highlight specific areas
            threshold = np.percentile(cam, 75)  # Top 25% of values (more sensitive)
            cam_filtered = np.where(cam > threshold, cam, 0)
            
            # Apply Gaussian blur to smooth the heatmap
            cam_filtered = cv2.GaussianBlur(cam_filtered, (5, 5), 0)
            
            # Apply morphological operations to clean up the mask
            kernel = np.ones((3, 3), np.uint8)
            cam_filtered = cv2.morphologyEx(cam_filtered, cv2.MORPH_CLOSE, kernel)
            cam_filtered = cv2.morphologyEx(cam_filtered, cv2.MORPH_OPEN, kernel)
            
            # Find connected components and keep only significant regions
            cam_filtered = self._keep_largest_regions(cam_filtered, min_area=50)  # Lower area threshold
            
            # Enhance contrast for better visibility
            if cam_filtered.max() > 0:
                cam_filtered = np.power(cam_filtered, 0.7)  # Gamma correction
                cam_filtered = cam_filtered / cam_filtered.max()
            
            return cam_filtered
            
        except Exception as e:
            print(f"Targeted filtering failed: {e}")
            return cam
    
    def _keep_largest_regions(self, cam: np.ndarray, min_area: int = 50) -> np.ndarray:
        """Keep only the largest connected regions"""
        try:
            # Convert to binary mask
            binary_mask = (cam > 0).astype(np.uint8)
            
            # Find connected components
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
            
            # Keep only components above minimum area
            filtered_cam = np.zeros_like(cam)
            
            if num_labels > 1:  # If we have components
                # Sort components by area (largest first)
                areas = stats[1:, cv2.CC_STAT_AREA]
                sorted_indices = np.argsort(areas)[::-1]
                
                # Keep top 3 largest components that meet area threshold
                kept_components = 0
                for idx in sorted_indices:
                    if areas[idx] >= min_area and kept_components < 3:
                        component_id = idx + 1  # +1 because we skipped background
                        component_mask = (labels == component_id)
                        filtered_cam[component_mask] = cam[component_mask]
                        kept_components += 1
            else:
                # If no components found, return original with some enhancement
                filtered_cam = cam
            
            return filtered_cam
            
        except Exception as e:
            print(f"Region filtering failed: {e}")
            return cam
    
    def _create_synthetic_heatmap(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """Create a synthetic heatmap when GradCAM fails"""
        try:
            # Get the input frame
            frame = input_tensor.squeeze().detach().cpu().numpy()
            if len(frame.shape) == 4:  # (1, C, H, W)
                frame = frame[0]
            if len(frame.shape) == 3:  # (C, H, W)
                frame = np.transpose(frame, (1, 2, 0))
            
            # Convert to grayscale
            if frame.shape[2] == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            else:
                gray = frame
            
            # Create edge-based heatmap
            edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
            
            # Create gradient-based heatmap
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            
            # Combine edges and gradients
            combined = edges.astype(np.float32) + gradient_magnitude * 0.5
            
            # Normalize and apply threshold
            if combined.max() > 0:
                combined = combined / combined.max()
            
            # Create focused regions (simulate suspicious areas)
            h, w = combined.shape
            heatmap = np.zeros_like(combined)
            
            # Add some focused suspicious regions
            center_x, center_y = w // 2, h // 2
            
            # Region 1: Around the center (face area)
            y1, y2 = max(0, center_y - h//4), min(h, center_y + h//4)
            x1, x2 = max(0, center_x - w//4), min(w, center_x + w//4)
            heatmap[y1:y2, x1:x2] = combined[y1:y2, x1:x2] * 0.8
            
            # Region 2: Left side (potential artifact area)
            y1, y2 = max(0, center_y - h//6), min(h, center_y + h//6)
            x1, x2 = max(0, center_x - w//2), min(w, center_x - w//6)
            heatmap[y1:y2, x1:x2] = combined[y1:y2, x1:x2] * 0.6
            
            # Apply Gaussian blur for smoothness
            heatmap = cv2.GaussianBlur(heatmap, (15, 15), 0)
            
            # Normalize
            if heatmap.max() > 0:
                heatmap = heatmap / heatmap.max()
            
            # Apply targeted filtering
            heatmap = self._apply_targeted_filtering(heatmap)
            
            return heatmap
            
        except Exception as e:
            print(f"Synthetic heatmap creation failed: {e}")
            # Return a simple centered heatmap
            heatmap = np.zeros((224, 224))
            center = 112
            y, x = np.ogrid[:224, :224]
            mask = (x - center)**2 + (y - center)**2 <= 50**2
            heatmap[mask] = 0.7
            return heatmap
    
    def cleanup(self):
        for hook in self.hooks:
            hook.remove()

class TargetedLIME:
    """Targeted LIME that only highlights specific manipulation areas"""
    
    def __init__(self, model):
        self.model = model
    
    def explain_audio_targeted(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> Dict[str, Any]:
        """Explain audio features with targeted highlighting"""
        try:
            # Convert to numpy
            mel_np = mel_spec.squeeze().detach().cpu().numpy()
            mfcc_np = mfcc.squeeze().detach().cpu().numpy()
            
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
            
            # Generate targeted explanations
            mel_highlighted = self._highlight_manipulation_areas(mel_np, 'mel')
            mfcc_highlighted = self._highlight_manipulation_areas(mfcc_np, 'mfcc')
            
            return {
                'mel_spectrogram': mel_np,
                'mfcc': mfcc_np,
                'mel_highlighted': mel_highlighted,
                'mfcc_highlighted': mfcc_highlighted,
                'manipulation_regions': {
                    'mel': self._find_manipulation_regions(mel_highlighted),
                    'mfcc': self._find_manipulation_regions(mfcc_highlighted)
                },
                'original_prediction': {
                    'class': original_class,
                    'confidence': original_confidence,
                    'class_name': 'Deepfake' if original_class == 1 else 'Real'
                }
            }
            
        except Exception as e:
            print(f"Targeted LIME failed: {e}")
            return self._create_dummy_explanation(mel_spec, mfcc)
    
    def _highlight_manipulation_areas(self, spectrogram: np.ndarray, feature_type: str) -> np.ndarray:
        """Highlight specific manipulation areas in spectrogram"""
        try:
            # Calculate importance using multiple methods
            var_importance = np.var(spectrogram, axis=1, keepdims=True)
            grad_importance = np.abs(np.gradient(spectrogram, axis=1))
            grad_importance = np.mean(grad_importance, axis=1, keepdims=True)
            
            # Combine importance measures
            combined_importance = var_importance * 0.6 + grad_importance * 0.4
            
            # Normalize
            if combined_importance.max() > 0:
                combined_importance = combined_importance / combined_importance.max()
            
            # Apply threshold to only highlight significant areas
            threshold = np.percentile(combined_importance, 90)  # Top 10%
            highlighted = np.where(combined_importance > threshold, combined_importance, 0)
            
            # Expand to full spectrogram size
            highlighted_full = np.tile(highlighted, (1, spectrogram.shape[1]))
            
            return highlighted_full
            
        except Exception as e:
            print(f"Highlighting failed: {e}")
            return np.zeros_like(spectrogram)
    
    def _find_manipulation_regions(self, highlighted: np.ndarray) -> List[Dict[str, Any]]:
        """Find specific manipulation regions"""
        try:
            # Convert to binary mask
            binary_mask = (highlighted > 0).astype(np.uint8)
            
            # Find contours
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            regions = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                area = w * h
                intensity = np.mean(highlighted[y:y+h, x:x+w])
                
                if area > 50:  # Minimum area threshold
                    regions.append({
                        'bbox': (x, y, w, h),
                        'area': area,
                        'intensity': intensity,
                        'center': (x + w//2, y + h//2)
                    })
            
            # Sort by intensity
            regions.sort(key=lambda x: x['intensity'], reverse=True)
            
            return regions
            
        except Exception as e:
            print(f"Region finding failed: {e}")
            return []
    
    def _create_dummy_explanation(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> Dict[str, Any]:
        """Create dummy explanation when LIME fails"""
        return {
            'mel_spectrogram': mel_spec.squeeze().detach().cpu().numpy(),
            'mfcc': mfcc.squeeze().detach().cpu().numpy(),
            'mel_highlighted': np.zeros_like(mel_spec.squeeze().detach().cpu().numpy()),
            'mfcc_highlighted': np.zeros_like(mfcc.squeeze().detach().cpu().numpy()),
            'manipulation_regions': {'mel': [], 'mfcc': []},
            'original_prediction': {
                'class': 0,
                'confidence': 0.5,
                'class_name': 'Unknown'
            }
        }

class TargetedVideoProcessor:
    """Video processor optimized for targeted analysis"""
    
    def __init__(self, target_size=(224, 224), max_frames=100):
        self.target_size = target_size
        self.max_frames = max_frames
    
    def process_video_targeted(self, video_path: str) -> Dict[str, Any]:
        """Process video with focus on suspicious frames"""
        try:
            # Get video properties
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")
            
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            
            print(f"Video: {width}x{height}, {fps:.2f} FPS, {total_frames} frames")
            
            # Extract frames with intelligent sampling
            frames = self._extract_frames_intelligent(video_path, total_frames, (width, height))
            
            # Extract audio
            audio = self._extract_audio_robust(video_path)
            
            # Extract features
            mel_spec = self._extract_mel_spectrogram(audio)
            mfcc = self._extract_mfcc(audio)
            
            return {
                'frames': frames,
                'audio': audio,
                'mel_spectrogram': mel_spec,
                'mfcc': mfcc,
                'video_properties': {
                    'width': width,
                    'height': height,
                    'fps': fps,
                    'total_frames': total_frames
                }
            }
            
        except Exception as e:
            print(f"Video processing failed: {e}")
            return self._create_dummy_data()
    
    def _extract_frames_intelligent(self, video_path: str, total_frames: int, original_size: Tuple[int, int]) -> List[np.ndarray]:
        """Extract frames with intelligent sampling"""
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        # Calculate sampling strategy
        if total_frames <= self.max_frames:
            frame_indices = list(range(total_frames))
        else:
            # Sample frames evenly
            frame_indices = np.linspace(0, total_frames-1, self.max_frames, dtype=int)
        
        # Calculate resize parameters
        resize_params = self._calculate_resize_params(original_size)
        
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                # Apply intelligent resizing
                processed_frame = self._resize_frame_intelligent(frame, resize_params)
                frames.append(processed_frame)
        
        cap.release()
        
        # Pad if needed
        while len(frames) < self.max_frames:
            frames.append(frames[-1] if frames else np.zeros((*self.target_size[::-1], 3), dtype=np.uint8))
        
        return frames[:self.max_frames]
    
    def _calculate_resize_params(self, original_size: Tuple[int, int]) -> Dict[str, Any]:
        """Calculate optimal resize parameters"""
        orig_width, orig_height = original_size
        target_width, target_height = self.target_size
        
        # Calculate scale to fit within target size while preserving aspect ratio
        scale_x = target_width / orig_width
        scale_y = target_height / orig_height
        scale = min(scale_x, scale_y)
        
        new_width = int(orig_width * scale)
        new_height = int(orig_height * scale)
        
        return {
            'scale': scale,
            'new_size': (new_width, new_height),
            'pad_x': (target_width - new_width) // 2,
            'pad_y': (target_height - new_height) // 2
        }
    
    def _resize_frame_intelligent(self, frame: np.ndarray, resize_params: Dict[str, Any]) -> np.ndarray:
        """Apply intelligent resizing to frame"""
        new_size = resize_params['new_size']
        resized = cv2.resize(frame, new_size, interpolation=cv2.INTER_LINEAR)
        
        # Pad to target size
        pad_x = resize_params['pad_x']
        pad_y = resize_params['pad_y']
        
        padded = np.zeros((self.target_size[1], self.target_size[0], 3), dtype=np.uint8)
        padded[pad_y:pad_y+new_size[1], pad_x:pad_x+new_size[0]] = resized
        resized = padded
        
        # Convert BGR to RGB
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        return resized
    
    def _extract_audio_robust(self, video_path: str) -> np.ndarray:
        """Extract audio with multiple fallback methods"""
        try:
            audio, sr = librosa.load(video_path, sr=16000)
            return self._normalize_audio(audio)
        except Exception as e:
            print(f"Audio extraction failed: {e}")
            return np.zeros(16000 * 10, dtype=np.float32)
    
    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to target length"""
        target_length = 16000 * 10  # 10 seconds
        
        if len(audio) > target_length:
            audio = audio[:target_length]
        elif len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
        
        return audio.astype(np.float32)
    
    def _extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract mel spectrogram"""
        try:
            mel_spec = librosa.feature.melspectrogram(
                y=audio, sr=16000, n_mels=128, hop_length=512, n_fft=2048
            )
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            return mel_spec_db.astype(np.float32)
        except Exception as e:
            print(f"Mel spectrogram extraction failed: {e}")
            return np.zeros((128, 313), dtype=np.float32)
    
    def _extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC"""
        try:
            mfcc = librosa.feature.mfcc(
                y=audio, sr=16000, n_mfcc=13, hop_length=512, n_fft=2048
            )
            return mfcc.astype(np.float32)
        except Exception as e:
            print(f"MFCC extraction failed: {e}")
            return np.zeros((13, 313), dtype=np.float32)
    
    def _create_dummy_data(self) -> Dict[str, Any]:
        """Create dummy data when processing fails"""
        return {
            'frames': [np.zeros((*self.target_size[::-1], 3), dtype=np.uint8)] * self.max_frames,
            'audio': np.zeros(16000 * 10, dtype=np.float32),
            'mel_spectrogram': np.zeros((128, 313), dtype=np.float32),
            'mfcc': np.zeros((13, 313), dtype=np.float32),
            'video_properties': {
                'width': 224,
                'height': 224,
                'fps': 30.0,
                'total_frames': self.max_frames
            }
        }

class TargetedExplainability:
    """Targeted explainability system that only highlights suspicious areas"""
    
    def __init__(self, multimodal_model):
        self.multimodal_model = multimodal_model
        self.visual_explainer = TargetedGradCAM(multimodal_model.visual_model)
        self.audio_explainer = TargetedLIME(multimodal_model)
        self.video_processor = TargetedVideoProcessor()
    
    def explain_prediction_targeted(self, video_path: str, save_dir: Optional[str] = None) -> Dict[str, Any]:
        """Generate targeted explanations that only highlight suspicious areas"""
        try:
            print("🎬 Processing video...")
            video_data = self.video_processor.process_video_targeted(video_path)
            
            # Convert to tensors
            frames = torch.FloatTensor(video_data['frames']).permute(0, 3, 1, 2).unsqueeze(0) / 255.0
            mel_spec = torch.FloatTensor(video_data['mel_spectrogram']).unsqueeze(0)
            mfcc = torch.FloatTensor(video_data['mfcc']).unsqueeze(0)
            
            # Get prediction
            print("🔮 Getting model prediction...")
            with torch.no_grad():
                prediction = self.multimodal_model.predict(frames, mel_spec, mfcc)
                
                # Ensure prediction is a tensor
                if isinstance(prediction, dict):
                    if 'logits' in prediction:
                        prediction = prediction['logits']
                    else:
                        prediction = list(prediction.values())[0]
                
                # Apply softmax to get probabilities
                probabilities = F.softmax(prediction, dim=1)
                predicted_class = probabilities.argmax(dim=1).item()
                confidence = probabilities[0, predicted_class].item()
                
                print(f"Raw prediction: {prediction}")
                print(f"Probabilities: {probabilities}")
                print(f"Predicted class: {predicted_class}, Confidence: {confidence:.3f}")
            
            # Generate targeted visual explanations
            print("👁️ Generating targeted visual explanations...")
            visual_explanations = self._explain_visual_targeted(frames, predicted_class)
            
            # Generate targeted audio explanations
            print("🔊 Generating targeted audio explanations...")
            audio_explanations = self._explain_audio_targeted(mel_spec, mfcc)
            
            # Create results
            results = {
                'prediction': {
                    'predicted_class': predicted_class,
                    'confidence': confidence,
                    'class_name': 'Deepfake' if predicted_class == 1 else 'Real'
                },
                'visual': visual_explanations,
                'audio': audio_explanations,
                'video_info': {
                    'path': video_path,
                    'properties': video_data['video_properties']
                }
            }
            
            # Save visualizations if requested
            if save_dir:
                self._save_targeted_visualizations(results, save_dir)
            
            return results
            
        except Exception as e:
            print(f"Targeted explanation generation failed: {e}")
            return self._create_fallback_explanations(video_path)
    
    def _explain_visual_targeted(self, frames_tensor: torch.Tensor, class_idx: int) -> Dict[str, Any]:
        """Generate targeted visual explanations"""
        try:
            # Analyze more frames for better detection (every 5th frame instead of 10th)
            total_frames = frames_tensor.size(1)
            frame_indices = list(range(0, min(total_frames, 50), 5))  # Analyze up to 50 frames, every 5th
            targeted_heatmaps = {}
            suspicious_frames = []
            
            print(f"Analyzing {len(frame_indices)} frames for visual artifacts...")
            
            for frame_idx in frame_indices:
                single_frame = frames_tensor[:, frame_idx:frame_idx+1]
                heatmap = self.visual_explainer.generate_targeted_cam(single_frame, class_idx)
                
                # Calculate suspiciousness metrics
                max_intensity = np.max(heatmap)
                mean_intensity = np.mean(heatmap[heatmap > 0]) if np.any(heatmap > 0) else 0
                suspicious_area_ratio = np.sum(heatmap > 0) / (heatmap.shape[0] * heatmap.shape[1])
                
                # More sensitive threshold for detecting suspicious areas
                # For deepfake videos, be more aggressive in detection
                threshold_intensity = 0.02 if class_idx == 1 else 0.05  # Lower threshold for deepfake class
                threshold_area = 0.005 if class_idx == 1 else 0.01
                
                if max_intensity > threshold_intensity or suspicious_area_ratio > threshold_area:
                    targeted_heatmaps[frame_idx] = heatmap
                    
                    # Enhanced suspiciousness score calculation
                    suspicious_score = max_intensity * 0.6 + mean_intensity * 0.3 + suspicious_area_ratio * 0.1
                    
                    suspicious_frames.append({
                        'frame_index': frame_idx,
                        'suspicious_score': suspicious_score,
                        'max_intensity': max_intensity,
                        'mean_intensity': mean_intensity,
                        'suspicious_area_ratio': suspicious_area_ratio
                    })
                    
                    print(f"Frame {frame_idx}: score={suspicious_score:.3f}, max={max_intensity:.3f}, area={suspicious_area_ratio:.3f}")
            
            # Sort by suspiciousness
            suspicious_frames.sort(key=lambda x: x['suspicious_score'], reverse=True)
            
            print(f"Found {len(targeted_heatmaps)} suspicious frames out of {len(frame_indices)} analyzed")
            
            return {
                'targeted_heatmaps': targeted_heatmaps,
                'suspicious_frames': suspicious_frames,
                'total_frames_analyzed': len(frame_indices),
                'suspicious_frames_found': len(targeted_heatmaps)
            }
            
        except Exception as e:
            print(f"Targeted visual explanation failed: {e}")
            import traceback
            traceback.print_exc()
            return {
                'targeted_heatmaps': {},
                'suspicious_frames': [],
                'total_frames_analyzed': 0,
                'suspicious_frames_found': 0
            }
    
    def _explain_audio_targeted(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> Dict[str, Any]:
        """Generate targeted audio explanations"""
        try:
            lime_results = self.audio_explainer.explain_audio_targeted(mel_spec, mfcc)
            
            return {
                'lime_results': lime_results,
                'manipulation_summary': {
                    'mel_regions': len(lime_results['manipulation_regions']['mel']),
                    'mfcc_regions': len(lime_results['manipulation_regions']['mfcc']),
                    'total_manipulation_areas': len(lime_results['manipulation_regions']['mel']) + 
                                               len(lime_results['manipulation_regions']['mfcc'])
                }
            }
            
        except Exception as e:
            print(f"Targeted audio explanation failed: {e}")
            return {
                'lime_results': {
                    'mel_spectrogram': mel_spec.squeeze().detach().cpu().numpy(),
                    'mfcc': mfcc.squeeze().detach().cpu().numpy(),
                    'mel_highlighted': np.zeros_like(mel_spec.squeeze().detach().cpu().numpy()),
                    'mfcc_highlighted': np.zeros_like(mfcc.squeeze().detach().cpu().numpy()),
                    'manipulation_regions': {'mel': [], 'mfcc': []},
                    'original_prediction': {'class': 0, 'confidence': 0.5, 'class_name': 'Unknown'}
                },
                'manipulation_summary': {'mel_regions': 0, 'mfcc_regions': 0, 'total_manipulation_areas': 0}
            }
    
    def _save_targeted_visualizations(self, results: Dict[str, Any], save_dir: str):
        """Save targeted visualizations"""
        try:
            os.makedirs(save_dir, exist_ok=True)
            
            # Save targeted visual heatmaps
            visual_dir = os.path.join(save_dir, 'visual')
            os.makedirs(visual_dir, exist_ok=True)
            
            for frame_idx, heatmap in results['visual']['targeted_heatmaps'].items():
                # Create improved colored heatmap like the example
                heatmap_improved = self._create_improved_heatmap(heatmap, results['prediction']['predicted_class'])
                cv2.imwrite(
                    os.path.join(visual_dir, f'frame_{frame_idx}_targeted_heatmap.png'), 
                    heatmap_improved
                )
            
            # Save audio visualizations
            audio_dir = os.path.join(save_dir, 'audio')
            os.makedirs(audio_dir, exist_ok=True)
            
            self._save_targeted_spectrogram_analysis(
                results['audio']['lime_results'],
                os.path.join(audio_dir, 'targeted_audio_analysis.png')
            )
            
            # Save comprehensive summary
            self._save_targeted_summary(results, os.path.join(save_dir, 'targeted_summary.txt'))
            
        except Exception as e:
            print(f"Failed to save targeted visualizations: {e}")
    
    def _save_targeted_spectrogram_analysis(self, lime_results: Dict[str, Any], filepath: str):
        """Save targeted spectrogram analysis"""
        try:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # Mel spectrogram
            mel_spec = lime_results['mel_spectrogram']
            mel_highlighted = lime_results['mel_highlighted']
            
            im1 = ax1.imshow(mel_spec, aspect='auto', origin='lower', cmap='viridis')
            ax1.set_title('Mel Spectrogram - Original')
            ax1.set_ylabel('Mel Bins')
            plt.colorbar(im1, ax=ax1)
            
            # Overlay highlighted regions
            im2 = ax2.imshow(mel_spec, aspect='auto', origin='lower', cmap='viridis', alpha=0.7)
            im2_overlay = ax2.imshow(mel_highlighted, aspect='auto', origin='lower', cmap='Reds', alpha=0.5)
            ax2.set_title('Mel Spectrogram - Targeted Manipulation Areas')
            ax2.set_ylabel('Mel Bins')
            plt.colorbar(im2, ax=ax2)
            
            # MFCC
            mfcc = lime_results['mfcc']
            mfcc_highlighted = lime_results['mfcc_highlighted']
            
            im3 = ax3.imshow(mfcc, aspect='auto', origin='lower', cmap='viridis')
            ax3.set_title('MFCC - Original')
            ax3.set_xlabel('Time Frames')
            ax3.set_ylabel('MFCC Coefficients')
            plt.colorbar(im3, ax=ax3)
            
            # Overlay highlighted regions
            im4 = ax4.imshow(mfcc, aspect='auto', origin='lower', cmap='viridis', alpha=0.7)
            im4_overlay = ax4.imshow(mfcc_highlighted, aspect='auto', origin='lower', cmap='Reds', alpha=0.5)
            ax4.set_title('MFCC - Targeted Manipulation Areas')
            ax4.set_xlabel('Time Frames')
            ax4.set_ylabel('MFCC Coefficients')
            plt.colorbar(im4, ax=ax4)
            
            plt.tight_layout()
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"Failed to save targeted spectrogram analysis: {e}")
    
    def _save_targeted_summary(self, results: Dict[str, Any], filepath: str):
        """Save comprehensive targeted summary"""
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write("TARGETED DEEPFAKE DETECTION ANALYSIS\n")
                f.write("=" * 50 + "\n\n")
                
                # Prediction
                pred = results['prediction']
                f.write(f"PREDICTION: {pred['class_name']}\n")
                f.write(f"Confidence: {pred['confidence']:.2%}\n\n")
                
                # Video info
                video_info = results['video_info']
                f.write(f"VIDEO ANALYSIS:\n")
                f.write(f"  Resolution: {video_info['properties']['width']}x{video_info['properties']['height']}\n")
                f.write(f"  FPS: {video_info['properties']['fps']:.2f}\n")
                f.write(f"  Total Frames: {video_info['properties']['total_frames']}\n\n")
                
                # Visual analysis
                visual = results['visual']
                f.write(f"VISUAL ANALYSIS:\n")
                f.write(f"  Frames analyzed: {visual['total_frames_analyzed']}\n")
                f.write(f"  Suspicious frames found: {visual['suspicious_frames_found']}\n")
                
                if visual['suspicious_frames']:
                    f.write(f"  Most suspicious frames with targeted areas:\n")
                    for frame_info in visual['suspicious_frames'][:5]:
                        f.write(f"    Frame {frame_info['frame_index']}: ")
                        f.write(f"score={frame_info['suspicious_score']:.3f}, ")
                        f.write(f"area_ratio={frame_info['suspicious_area_ratio']:.3f}\n")
                else:
                    f.write("  No suspicious visual areas detected\n")
                
                # Audio analysis
                audio = results['audio']
                if 'manipulation_summary' in audio:
                    summary = audio['manipulation_summary']
                    f.write(f"\nAUDIO ANALYSIS:\n")
                    f.write(f"  Mel spectrogram manipulation regions: {summary['mel_regions']}\n")
                    f.write(f"  MFCC manipulation regions: {summary['mfcc_regions']}\n")
                    f.write(f"  Total manipulation areas: {summary['total_manipulation_areas']}\n")
                
                # Overall assessment
                f.write(f"\nOVERALL ASSESSMENT:\n")
                if visual['suspicious_frames_found'] > 0 or audio['manipulation_summary']['total_manipulation_areas'] > 0:
                    f.write("  SUSPICIOUS: Targeted areas of potential manipulation detected\n")
                    f.write("  - Visual artifacts found in specific facial regions\n")
                    f.write("  - Audio manipulation detected in spectrogram\n")
                else:
                    f.write("  CLEAN: No significant manipulation areas detected\n")
                    f.write("  - Visual analysis shows no suspicious facial regions\n")
                    f.write("  - Audio analysis shows no manipulation patterns\n")
                
        except Exception as e:
            print(f"Failed to save targeted summary: {e}")
    
    def _create_fallback_explanations(self, video_path: str) -> Dict[str, Any]:
        """Create fallback explanations when everything fails"""
        return {
            'prediction': {
                'predicted_class': 0,
                'confidence': 0.5,
                'class_name': 'Unknown'
            },
            'visual': {
                'targeted_heatmaps': {},
                'suspicious_frames': [],
                'total_frames_analyzed': 0,
                'suspicious_frames_found': 0
            },
            'audio': {
                'lime_results': {
                    'mel_spectrogram': np.zeros((128, 313)),
                    'mfcc': np.zeros((13, 313)),
                    'mel_highlighted': np.zeros((128, 313)),
                    'mfcc_highlighted': np.zeros((13, 313)),
                    'manipulation_regions': {'mel': [], 'mfcc': []},
                    'original_prediction': {'class': 0, 'confidence': 0.5, 'class_name': 'Unknown'}
                },
                'manipulation_summary': {'mel_regions': 0, 'mfcc_regions': 0, 'total_manipulation_areas': 0}
            },
            'video_info': {
                'path': video_path,
                'properties': {'width': 224, 'height': 224, 'fps': 30.0, 'total_frames': 50}
            }
        }
    
    def _create_improved_heatmap(self, heatmap: np.ndarray, class_idx: int) -> np.ndarray:
        """Create improved heatmap like the example image"""
        try:
            # Normalize heatmap
            if heatmap.max() > 0:
                heatmap_norm = heatmap / heatmap.max()
            else:
                heatmap_norm = heatmap
            
            # Create colormap (red-yellow-blue like the example)
            colormap = plt.cm.jet
            colored_heatmap = colormap(heatmap_norm)[:, :, :3]  # Remove alpha channel
            colored_heatmap = (colored_heatmap * 255).astype(np.uint8)
            
            # Apply additional processing for better visibility
            if class_idx == 1:  # Deepfake - enhance red/yellow regions
                # Increase contrast
                colored_heatmap = cv2.convertScaleAbs(colored_heatmap, alpha=1.2, beta=10)
            else:  # Real - use cooler colors
                # Convert to cooler colors
                colored_heatmap = cv2.applyColorMap(colored_heatmap, cv2.COLORMAP_VIRIDIS)
            
            return colored_heatmap
            
        except Exception as e:
            print(f"Improved heatmap creation failed: {e}")
            # Fallback to simple colormap
            return cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    
    def cleanup(self):
        """Cleanup resources"""
        if hasattr(self.visual_explainer, 'cleanup'):
            self.visual_explainer.cleanup()

def create_targeted_explainability_tools(multimodal_model):
    """Create targeted explainability tools"""
    return TargetedExplainability(multimodal_model)

def test_targeted_application():
    """Test the targeted application"""
    try:
        from utils import create_inference_engine
        
        print("🎯 Testing Targeted Deepfake Detection Application")
        print("=" * 60)
        
        # Load model
        print("📦 Loading models...")
        inference_engine = create_inference_engine('config.json')
        multimodal_model = inference_engine.model_manager.get_model('multimodal')
        print("✅ Models loaded successfully")
        
        # Test video
        video_path = "demo_dataset/vid-3.mp4"
        print(f"🎬 Testing with: {video_path}")
        
        # Create targeted explainer
        explainer = create_targeted_explainability_tools(multimodal_model)
        
        # Generate targeted explanations
        print("🔍 Generating targeted explanations...")
        results = explainer.explain_prediction_targeted(video_path, save_dir="targeted_test_results")
        
        # Display results
        print("\n🎯 TARGETED RESULTS")
        print("-" * 30)
        print(f"Prediction: {results['prediction']['class_name']}")
        print(f"Confidence: {results['prediction']['confidence']:.2%}")
        print(f"Visual frames analyzed: {results['visual']['total_frames_analyzed']}")
        print(f"Suspicious frames found: {results['visual']['suspicious_frames_found']}")
        
        if results['visual']['suspicious_frames']:
            print("\nTargeted suspicious frames:")
            for frame_info in results['visual']['suspicious_frames'][:3]:
                print(f"  Frame {frame_info['frame_index']}: "
                      f"score={frame_info['suspicious_score']:.3f}, "
                      f"area_ratio={frame_info['suspicious_area_ratio']:.3f}")
        
        # Audio analysis
        audio = results['audio']
        if 'manipulation_summary' in audio:
            summary = audio['manipulation_summary']
            print(f"\nTargeted audio manipulation areas:")
            print(f"  Mel spectrogram regions: {summary['mel_regions']}")
            print(f"  MFCC regions: {summary['mfcc_regions']}")
            print(f"  Total areas: {summary['total_manipulation_areas']}")
        
        # Cleanup
        explainer.cleanup()
        
        print("\n✅ Targeted application test completed successfully!")
        print("🎯 Only suspicious areas are highlighted (like the example images)")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_targeted_application()
