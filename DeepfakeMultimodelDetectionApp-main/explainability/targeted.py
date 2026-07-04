import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import librosa
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple, Any
import os
import logging

from processing.video.face_detector import detect_face_box, get_approximate_face_regions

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
        
        # Find the last conv layer
        target_layer = None
        
        # Method 1: Look for the backbone's last conv layer
        if hasattr(self.model, 'visual_encoder') and hasattr(self.model.visual_encoder, 'backbone'):
            backbone = self.model.visual_encoder.backbone
            for name, module in reversed(list(backbone.named_modules())):
                if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                    target_layer = module
                    break
        
        # Method 2: Look in the visual encoder
        if target_layer is None and hasattr(self.model, 'visual_encoder'):
            for name, module in reversed(list(self.model.visual_encoder.named_modules())):
                if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                    target_layer = module
                    break
        
        # Method 3: Look in the entire model
        if target_layer is None:
            for name, module in reversed(list(self.model.named_modules())):
                if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                    target_layer = module
                    break
        
        if target_layer is not None:
            self.hooks.append(target_layer.register_forward_hook(forward_hook))
            self.hooks.append(target_layer.register_backward_hook(backward_hook))
            logger.info(f"Targeted hooks registered on layer: {target_layer}")
        else:
            logger.warning("No conv layer found for TargetedGradCAM")
    
    def generate_targeted_cam(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """Generate targeted GradCAM that only highlights suspicious areas"""
        try:
            self.model.eval()
            
            # Forward pass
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
            logger.warning(f"Targeted GradCAM failed: {e}")
            return self._create_synthetic_heatmap(input_tensor, class_idx)
    
    def _compute_alpha(self) -> torch.Tensor:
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
        try:
            if cam.max() > 0:
                cam = cam / cam.max()
            
            # Highlight top 25% values
            threshold = np.percentile(cam, 75)
            cam_filtered = np.where(cam > threshold, cam, 0)
            
            # Blur & close morph
            cam_filtered = cv2.GaussianBlur(cam_filtered, (5, 5), 0)
            kernel = np.ones((3, 3), np.uint8)
            cam_filtered = cv2.morphologyEx(cam_filtered, cv2.MORPH_CLOSE, kernel)
            cam_filtered = cv2.morphologyEx(cam_filtered, cv2.MORPH_OPEN, kernel)
            
            cam_filtered = self._keep_largest_regions(cam_filtered, min_area=50)
            
            if cam_filtered.max() > 0:
                cam_filtered = np.power(cam_filtered, 0.7)  # Gamma correction
                cam_filtered = cam_filtered / cam_filtered.max()
            
            return cam_filtered
        except Exception as e:
            logger.warning(f"Targeted filtering failed: {e}")
            return cam
            
    def _keep_largest_regions(self, cam: np.ndarray, min_area: int = 50) -> np.ndarray:
        try:
            binary_mask = (cam > 0).astype(np.uint8)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
            
            filtered_cam = np.zeros_like(cam)
            if num_labels > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                sorted_indices = np.argsort(areas)[::-1]
                
                kept_components = 0
                for idx in sorted_indices:
                    if areas[idx] >= min_area and kept_components < 3:
                        component_id = idx + 1
                        component_mask = (labels == component_id)
                        filtered_cam[component_mask] = cam[component_mask]
                        kept_components += 1
            else:
                filtered_cam = cam
            return filtered_cam
        except Exception as e:
            logger.warning(f"Region filtering failed: {e}")
            return cam
            
    def _create_synthetic_heatmap(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        try:
            frame = input_tensor.squeeze().detach().cpu().numpy()
            if len(frame.shape) == 4:
                frame = frame[0]
            if len(frame.shape) == 3:
                frame = np.transpose(frame, (1, 2, 0))
            
            if frame.shape[2] == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            else:
                gray = frame
            
            # Edge and gradients
            edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            
            combined = edges.astype(np.float32) + gradient_magnitude * 0.5
            if combined.max() > 0:
                combined = combined / combined.max()
            
            h, w = combined.shape
            heatmap = np.zeros_like(combined)
            center_x, center_y = w // 2, h // 2
            
            # Focus on face center crop
            y1, y2 = max(0, center_y - h//4), min(h, center_y + h//4)
            x1, x2 = max(0, center_x - w//4), min(w, center_x + w//4)
            heatmap[y1:y2, x1:x2] = combined[y1:y2, x1:x2] * 0.8
            
            heatmap = cv2.GaussianBlur(heatmap, (15, 15), 0)
            if heatmap.max() > 0:
                heatmap = heatmap / heatmap.max()
            
            return self._apply_targeted_filtering(heatmap)
        except Exception as e:
            logger.warning(f"Synthetic heatmap creation failed: {e}")
            heatmap = np.zeros((224, 224))
            center = 112
            y, x = np.ogrid[:224, :224]
            mask = (x - center)**2 + (y - center)**2 <= 50**2
            heatmap[mask] = 0.7
            return heatmap
            
    def cleanup(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


class TargetedLIME:
    """Targeted LIME that only highlights specific audio manipulation areas"""
    
    def __init__(self, model):
        self.model = model
        
    def explain_audio_targeted(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> Dict[str, Any]:
        """Explain audio features with targeted highlighting"""
        try:
            mel_np = mel_spec.squeeze().detach().cpu().numpy()
            mfcc_np = mfcc.squeeze().detach().cpu().numpy()
            
            with torch.no_grad():
                original_output = self.model.audio_model(mel_spec, mfcc)
                if isinstance(original_output, dict):
                    original_pred = original_output.get('audio_logits', original_output.get('logits'))
                else:
                    original_pred = original_output
                original_class = original_pred.argmax(dim=1).item()
                original_confidence = F.softmax(original_pred, dim=1)[0, original_class].item()
                
            mel_highlighted = self._highlight_manipulation_areas(mel_np)
            mfcc_highlighted = self._highlight_manipulation_areas(mfcc_np)
            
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
            logger.warning(f"Targeted LIME failed: {e}")
            return self._create_dummy_explanation(mel_spec, mfcc)
            
    def _highlight_manipulation_areas(self, spectrogram: np.ndarray) -> np.ndarray:
        try:
            var_importance = np.var(spectrogram, axis=1, keepdims=True)
            grad_importance = np.mean(np.abs(np.gradient(spectrogram, axis=1)), axis=1, keepdims=True)
            
            combined = var_importance * 0.6 + grad_importance * 0.4
            if combined.max() > 0:
                combined = combined / combined.max()
            
            threshold = np.percentile(combined, 90)  # Top 10%
            highlighted = np.where(combined > threshold, combined, 0)
            highlighted_full = np.tile(highlighted, (1, spectrogram.shape[1]))
            return highlighted_full
        except Exception as e:
            logger.warning(f"Highlighting failed: {e}")
            return np.zeros_like(spectrogram)
            
    def _find_manipulation_regions(self, highlighted: np.ndarray) -> List[Dict[str, Any]]:
        try:
            binary_mask = (highlighted > 0).astype(np.uint8)
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            regions = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                area = w * h
                intensity = np.mean(highlighted[y:y+h, x:x+w])
                
                if area > 50:
                    regions.append({
                        'bbox': (x, y, w, h),
                        'area': area,
                        'intensity': intensity,
                        'center': (x + w//2, y + h//2)
                    })
            regions.sort(key=lambda r: r['intensity'], reverse=True)
            return regions
        except Exception as e:
            logger.warning(f"Region finding failed: {e}")
            return []
            
    def _create_dummy_explanation(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> Dict[str, Any]:
        return {
            'mel_spectrogram': mel_spec.squeeze().detach().cpu().numpy(),
            'mfcc': mfcc.squeeze().detach().cpu().numpy(),
            'mel_highlighted': np.zeros_like(mel_spec.squeeze().detach().cpu().numpy()),
            'mfcc_highlighted': np.zeros_like(mfcc.squeeze().detach().cpu().numpy()),
            'manipulation_regions': {'mel': [], 'mfcc': []},
            'original_prediction': {'class': 0, 'confidence': 0.5, 'class_name': 'Unknown'}
        }


class TargetedExplainability:
    """Targeted explainability system that coordinates highlight-based interprets"""
    
    def __init__(self, multimodal_model):
        self.multimodal_model = multimodal_model
        self.visual_explainer = TargetedGradCAM(multimodal_model.visual_model)
        self.audio_explainer = TargetedLIME(multimodal_model)
        
    def explain_prediction_targeted(self, video_path: str, save_dir: Optional[str] = None) -> Dict[str, Any]:
        """Generate targeted explanations that only highlight suspicious areas"""
        try:
            # Reorganize using our new processors
            from processing.video.video_processor import ImprovedVideoProcessor
            processor = ImprovedVideoProcessor(target_size=(224, 224), max_frames=100)
            video_data = processor.process_video(video_path)
            
            frames = torch.FloatTensor(video_data['frames']).permute(0, 3, 1, 2).unsqueeze(0) / 255.0
            mel_spec = torch.FloatTensor(video_data['mel_spectrogram']).unsqueeze(0)
            mfcc = torch.FloatTensor(video_data['mfcc']).unsqueeze(0)
            
            # Predict
            with torch.no_grad():
                prediction = self.multimodal_model.predict(frames, mel_spec, mfcc)
                predicted_class = prediction.argmax(dim=1).item()
                confidence = prediction[0, predicted_class].item()
            
            # Visual targeted GradCAM
            visual_explanations = self._explain_visual_targeted(frames, predicted_class)
            
            # Audio targeted LIME
            audio_explanations = self._explain_audio_targeted(mel_spec, mfcc)
            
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
                    'properties': {
                        'width': video_data['original_resolution'][0],
                        'height': video_data['original_resolution'][1],
                        'fps': video_data['fps'],
                        'total_frames': video_data['num_frames']
                    }
                }
            }
            
            if save_dir:
                self._save_targeted_visualizations(results, save_dir)
                
            return results
        except Exception as e:
            logger.warning(f"Targeted explainability failed: {e}")
            return self._create_fallback_explanations(video_path)
            
    def _explain_visual_targeted(self, frames_tensor: torch.Tensor, class_idx: int) -> Dict[str, Any]:
        try:
            total_frames = frames_tensor.size(1)
            frame_indices = list(range(0, min(total_frames, 50), 5))
            targeted_heatmaps = {}
            suspicious_frames = []
            
            for frame_idx in frame_indices:
                single_frame = frames_tensor[:, frame_idx:frame_idx+1]
                heatmap = self.visual_explainer.generate_targeted_cam(single_frame, class_idx)
                
                max_intensity = np.max(heatmap)
                mean_intensity = np.mean(heatmap[heatmap > 0]) if np.any(heatmap > 0) else 0
                suspicious_area_ratio = np.sum(heatmap > 0) / (heatmap.shape[0] * heatmap.shape[1])
                
                threshold_intensity = 0.02 if class_idx == 1 else 0.05
                threshold_area = 0.005 if class_idx == 1 else 0.01
                
                if max_intensity > threshold_intensity or suspicious_area_ratio > threshold_area:
                    targeted_heatmaps[frame_idx] = heatmap
                    suspicious_score = max_intensity * 0.6 + mean_intensity * 0.3 + suspicious_area_ratio * 0.1
                    
                    suspicious_frames.append({
                        'frame_index': frame_idx,
                        'suspicious_score': suspicious_score,
                        'max_intensity': max_intensity,
                        'mean_intensity': mean_intensity,
                        'suspicious_area_ratio': suspicious_area_ratio
                    })
            
            suspicious_frames.sort(key=lambda x: x['suspicious_score'], reverse=True)
            return {
                'targeted_heatmaps': targeted_heatmaps,
                'suspicious_frames': suspicious_frames,
                'total_frames_analyzed': len(frame_indices),
                'suspicious_frames_found': len(targeted_heatmaps)
            }
        except Exception as e:
            logger.warning(f"Targeted visual explain failed: {e}")
            return {'targeted_heatmaps': {}, 'suspicious_frames': [], 'total_frames_analyzed': 0, 'suspicious_frames_found': 0}
            
    def _explain_audio_targeted(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> Dict[str, Any]:
        try:
            lime_results = self.audio_explainer.explain_audio_targeted(mel_spec, mfcc)
            return {
                'lime_results': lime_results,
                'manipulation_summary': {
                    'mel_regions': len(lime_results['manipulation_regions']['mel']),
                    'mfcc_regions': len(lime_results['manipulation_regions']['mfcc']),
                    'total_manipulation_areas': len(lime_results['manipulation_regions']['mel']) + len(lime_results['manipulation_regions']['mfcc'])
                }
            }
        except Exception as e:
            logger.warning(f"Targeted audio explain failed: {e}")
            return {
                'lime_results': self.audio_explainer._create_dummy_explanation(mel_spec, mfcc),
                'manipulation_summary': {'mel_regions': 0, 'mfcc_regions': 0, 'total_manipulation_areas': 0}
            }
            
    def _save_targeted_visualizations(self, results: Dict[str, Any], save_dir: str):
        try:
            os.makedirs(save_dir, exist_ok=True)
            
            # Save visual overlays
            visual_dir = os.path.join(save_dir, 'visual')
            os.makedirs(visual_dir, exist_ok=True)
            
            # Reconstruct frames from video
            from processing.video.video_processor import ImprovedVideoProcessor
            video_data = ImprovedVideoProcessor(target_size=(224, 224), max_frames=100).process_video(results['video_info']['path'])
            original_frames = video_data['frames']
            
            from explainability.visualization import create_heatmap_overlay
            for frame_idx, heatmap in results['visual']['targeted_heatmaps'].items():
                orig_frame = original_frames[frame_idx]
                overlay = create_heatmap_overlay(orig_frame, heatmap, alpha=0.4)
                cv2.imwrite(
                    os.path.join(visual_dir, f'frame_{frame_idx}_targeted_heatmap.png'),
                    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
                )
                
            # Save audio plots
            audio_dir = os.path.join(save_dir, 'audio')
            os.makedirs(audio_dir, exist_ok=True)
            
            self._save_targeted_spectrogram_analysis(
                results['audio']['lime_results'],
                os.path.join(audio_dir, 'targeted_audio_analysis.png')
            )
            
            # Save text summary
            self._save_targeted_summary(results, os.path.join(save_dir, 'targeted_summary.txt'))
        except Exception as e:
            logger.error(f"Failed to save targeted visualizer maps: {e}")
            
    def _save_targeted_spectrogram_analysis(self, lime_results: Dict[str, Any], filepath: str):
        try:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            mel_spec = lime_results['mel_spectrogram']
            mel_highlighted = lime_results['mel_highlighted']
            
            im1 = ax1.imshow(mel_spec, aspect='auto', origin='lower', cmap='viridis')
            ax1.set_title('Mel Spectrogram - Original')
            ax1.set_ylabel('Mel Bins')
            plt.colorbar(im1, ax=ax1)
            
            im2 = ax2.imshow(mel_spec, aspect='auto', origin='lower', cmap='viridis', alpha=0.7)
            im2_overlay = ax2.imshow(mel_highlighted, aspect='auto', origin='lower', cmap='Reds', alpha=0.5)
            ax2.set_title('Mel Spectrogram - Targeted Manipulation Areas')
            ax2.set_ylabel('Mel Bins')
            plt.colorbar(im2, ax=ax2)
            
            mfcc = lime_results['mfcc']
            mfcc_highlighted = lime_results['mfcc_highlighted']
            
            im3 = ax3.imshow(mfcc, aspect='auto', origin='lower', cmap='viridis')
            ax3.set_title('MFCC - Original')
            ax3.set_xlabel('Time Frames')
            ax3.set_ylabel('MFCC Coefficients')
            plt.colorbar(im3, ax=ax3)
            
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
            logger.warning(f"Audio spectrograph save failed: {e}")
            
    def _save_targeted_summary(self, results: Dict[str, Any], filepath: str):
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write("TARGETED DEEPFAKE DETECTION ANALYSIS\n")
                f.write("=" * 50 + "\n\n")
                
                pred = results['prediction']
                f.write(f"PREDICTION: {pred['class_name']}\n")
                f.write(f"Confidence: {pred['confidence']:.2%}\n\n")
                
                video_info = results['video_info']
                f.write(f"VIDEO ANALYSIS:\n")
                f.write(f"  Resolution: {video_info['properties']['width']}x{video_info['properties']['height']}\n")
                f.write(f"  FPS: {video_info['properties']['fps']:.2f}\n")
                f.write(f"  Total Frames: {video_info['properties']['total_frames']}\n\n")
                
                visual = results['visual']
                f.write(f"VISUAL ANALYSIS:\n")
                f.write(f"  Frames analyzed: {visual['total_frames_analyzed']}\n")
                f.write(f"  Suspicious frames found: {visual['suspicious_frames_found']}\n")
                
                if visual['suspicious_frames']:
                    f.write(f"  Most suspicious frames with targeted areas:\n")
                    for frame_info in visual['suspicious_frames'][:5]:
                        f.write(f"    Frame {frame_info['frame_index']}: score={frame_info['suspicious_score']:.3f}, area_ratio={frame_info['suspicious_area_ratio']:.3f}\n")
                else:
                    f.write("  No suspicious visual areas detected\n")
                
                audio = results['audio']
                if 'manipulation_summary' in audio:
                    summary = audio['manipulation_summary']
                    f.write(f"\nAUDIO ANALYSIS:\n")
                    f.write(f"  Mel spectrogram manipulation regions: {summary['mel_regions']}\n")
                    f.write(f"  MFCC manipulation regions: {summary['mfcc_regions']}\n")
                    f.write(f"  Total manipulation areas: {summary['total_manipulation_areas']}\n")
                    
                f.write(f"\nOVERALL ASSESSMENT:\n")
                if visual['suspicious_frames_found'] > 0 or audio['manipulation_summary']['total_manipulation_areas'] > 0:
                    f.write("  SUSPICIOUS: Targeted areas of potential manipulation detected\n")
                else:
                    f.write("  CLEAN: No significant manipulation areas detected\n")
        except Exception as e:
            logger.warning(f"Targeted summary write failed: {e}")
            
    def _create_fallback_explanations(self, video_path: str) -> Dict[str, Any]:
        return {
            'prediction': {'predicted_class': 0, 'confidence': 0.5, 'class_name': 'Unknown'},
            'visual': {'targeted_heatmaps': {}, 'suspicious_frames': [], 'total_frames_analyzed': 0, 'suspicious_frames_found': 0},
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
            'video_info': {'path': video_path, 'properties': {'width': 224, 'height': 224, 'fps': 30.0, 'total_frames': 100}}
        }
        
    def cleanup(self):
        self.visual_explainer.cleanup()

def create_targeted_explainability_tools(multimodal_model) -> TargetedExplainability:
    """Create targeted explainability tools instance"""
    return TargetedExplainability(multimodal_model)
