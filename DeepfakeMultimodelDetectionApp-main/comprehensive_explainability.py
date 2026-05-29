#!/usr/bin/env python3
"""
Comprehensive explainability system for deepfake detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
import os
from robust_gradcam import RobustGradCAM, RobustLIME
from robust_audio_processor import RobustAudioProcessor
from robust_frame_processor import RobustFrameProcessor

class ComprehensiveExplainability:
    """Comprehensive explainability system for multimodal deepfake detection"""
    
    def __init__(self, multimodal_model):
        self.multimodal_model = multimodal_model
        self.visual_explainer = RobustGradCAM(multimodal_model.visual_model)
        self.audio_explainer = RobustLIME(multimodal_model)
        self.audio_processor = RobustAudioProcessor()
        self.frame_processor = RobustFrameProcessor()
    
    def explain_prediction(self, 
                          video_path: str,
                          class_idx: Optional[int] = None,
                          save_dir: Optional[str] = None) -> Dict[str, Any]:
        """Generate comprehensive explanations for video prediction"""
        try:
            # Process video
            print("🎬 Processing video...")
            frame_result = self.frame_processor.process_video_frames(video_path)
            audio_result = self.audio_processor.process_audio_complete(video_path)
            
            frames_tensor = frame_result['frames_tensor']
            mel_spec = torch.FloatTensor(audio_result['mel_spectrogram']).unsqueeze(0)
            mfcc = torch.FloatTensor(audio_result['mfcc']).unsqueeze(0)
            
            # Get model prediction
            print("🔮 Getting model prediction...")
            with torch.no_grad():
                prediction = self.multimodal_model.predict(frames_tensor, mel_spec, mfcc)
                predicted_class = prediction.argmax(dim=1).item()
                confidence = prediction[0, predicted_class].item()
            
            if class_idx is None:
                class_idx = predicted_class
            
            # Generate visual explanations
            print("👁️ Generating visual explanations...")
            visual_explanations = self._explain_visual(frames_tensor, class_idx)
            
            # Generate audio explanations
            print("🔊 Generating audio explanations...")
            audio_explanations = self._explain_audio(mel_spec, mfcc)
            
            # Create comprehensive results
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
                    'num_frames': frame_result['num_frames'],
                    'duration': audio_result['duration'],
                    'resolution': f"{frame_result['video_properties']['width']}x{frame_result['video_properties']['height']}"
                }
            }
            
            # Save visualizations if requested
            if save_dir:
                self._save_explanations(results, save_dir)
            
            return results
            
        except Exception as e:
            print(f"❌ Explanation generation failed: {e}")
            return self._create_fallback_explanations(video_path)
    
    def _explain_visual(self, frames_tensor: torch.Tensor, class_idx: int) -> Dict[str, Any]:
        """Generate visual explanations using GradCAM++"""
        try:
            # Generate CAM for each frame (sample every 10th frame for efficiency)
            frame_indices = list(range(0, frames_tensor.size(1), 10))
            heatmaps = {}
            
            for frame_idx in frame_indices:
                # Extract single frame
                single_frame = frames_tensor[:, frame_idx:frame_idx+1]  # (1, 1, C, H, W)
                
                # Generate heatmap
                heatmap = self.visual_explainer.generate_cam(single_frame, class_idx)
                heatmaps[frame_idx] = heatmap
            
            # Create summary statistics
            all_heatmaps = list(heatmaps.values())
            avg_heatmap = np.mean(all_heatmaps, axis=0)
            max_heatmap = np.max(all_heatmaps, axis=0)
            
            return {
                'heatmaps': heatmaps,
                'summary': {
                    'average_heatmap': avg_heatmap,
                    'max_heatmap': max_heatmap,
                    'suspicious_frames': self._identify_suspicious_frames(heatmaps),
                    'total_frames_analyzed': len(heatmaps)
                }
            }
            
        except Exception as e:
            print(f"Visual explanation failed: {e}")
            return self._create_dummy_visual_explanation()
    
    def _explain_audio(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> Dict[str, Any]:
        """Generate audio explanations using LIME"""
        try:
            # Generate LIME explanations
            lime_results = self.audio_explainer.explain_audio(mel_spec, mfcc)
            
            # Create spectrogram visualizations
            mel_vis = self._create_spectrogram_visualization(
                mel_spec.squeeze().numpy(), 
                lime_results['mel_importance'],
                'Mel Spectrogram'
            )
            
            mfcc_vis = self._create_spectrogram_visualization(
                mfcc.squeeze().numpy(),
                lime_results['mfcc_importance'],
                'MFCC'
            )
            
            return {
                'lime_results': lime_results,
                'visualizations': {
                    'mel_spectrogram': mel_vis,
                    'mfcc': mfcc_vis
                },
                'manipulation_areas': self._identify_audio_manipulation_areas(lime_results)
            }
            
        except Exception as e:
            print(f"Audio explanation failed: {e}")
            return self._create_dummy_audio_explanation()
    
    def _identify_suspicious_frames(self, heatmaps: Dict[int, np.ndarray]) -> List[Dict[str, Any]]:
        """Identify frames with suspicious regions"""
        suspicious_frames = []
        
        for frame_idx, heatmap in heatmaps.items():
            # Calculate suspiciousness score
            max_intensity = np.max(heatmap)
            mean_intensity = np.mean(heatmap)
            suspicious_score = max_intensity * mean_intensity
            
            # Identify hot spots
            hot_spots = self._find_hot_spots(heatmap)
            
            if suspicious_score > 0.3 or len(hot_spots) > 0:  # Threshold for suspiciousness
                suspicious_frames.append({
                    'frame_index': frame_idx,
                    'suspicious_score': suspicious_score,
                    'max_intensity': max_intensity,
                    'hot_spots': hot_spots
                })
        
        # Sort by suspiciousness score
        suspicious_frames.sort(key=lambda x: x['suspicious_score'], reverse=True)
        
        return suspicious_frames
    
    def _find_hot_spots(self, heatmap: np.ndarray, threshold: float = 0.7) -> List[Dict[str, Any]]:
        """Find hot spots in heatmap"""
        hot_spots = []
        
        # Find regions above threshold
        binary_mask = heatmap > threshold
        
        # Find contours
        contours, _ = cv2.findContours(
            binary_mask.astype(np.uint8), 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate intensity in this region
            region_intensity = np.mean(heatmap[y:y+h, x:x+w])
            
            hot_spots.append({
                'bbox': (x, y, w, h),
                'intensity': region_intensity,
                'area': w * h
            })
        
        return hot_spots
    
    def _identify_audio_manipulation_areas(self, lime_results: Dict[str, Any]) -> Dict[str, Any]:
        """Identify areas in audio that suggest manipulation"""
        mel_importance = lime_results['mel_importance']
        mfcc_importance = lime_results['mfcc_importance']
        
        # Find high-importance regions
        mel_threshold = np.percentile(mel_importance, 90)
        mfcc_threshold = np.percentile(mfcc_importance, 90)
        
        mel_manipulation = np.where(mel_importance > mel_threshold)
        mfcc_manipulation = np.where(mfcc_importance > mfcc_threshold)
        
        return {
            'mel_manipulation_regions': {
                'indices': list(zip(mel_manipulation[0], mel_manipulation[1])),
                'count': len(mel_manipulation[0]),
                'threshold': mel_threshold
            },
            'mfcc_manipulation_regions': {
                'indices': list(zip(mfcc_manipulation[0], mfcc_manipulation[1])),
                'count': len(mfcc_manipulation[0]),
                'threshold': mfcc_threshold
            }
        }
    
    def _create_spectrogram_visualization(self, spectrogram: np.ndarray, 
                                        importance: np.ndarray, 
                                        title: str) -> Dict[str, Any]:
        """Create spectrogram visualization with importance overlay"""
        try:
            # Normalize importance for visualization
            if importance.max() > importance.min():
                importance_norm = (importance - importance.min()) / (importance.max() - importance.min())
            else:
                importance_norm = importance
            
            # Create overlay
            overlay = np.zeros((*spectrogram.shape, 3))
            overlay[:, :, 0] = spectrogram  # Original in red channel
            overlay[:, :, 1] = importance_norm  # Importance in green channel
            
            return {
                'original': spectrogram,
                'importance': importance_norm,
                'overlay': overlay,
                'title': title
            }
            
        except Exception as e:
            print(f"Spectrogram visualization failed: {e}")
            return {
                'original': spectrogram,
                'importance': np.zeros_like(spectrogram),
                'overlay': np.zeros((*spectrogram.shape, 3)),
                'title': title
            }
    
    def _save_explanations(self, results: Dict[str, Any], save_dir: str):
        """Save explanation visualizations"""
        try:
            os.makedirs(save_dir, exist_ok=True)
            
            # Save visual heatmaps
            visual_dir = os.path.join(save_dir, 'visual')
            os.makedirs(visual_dir, exist_ok=True)
            
            for frame_idx, heatmap in results['visual']['heatmaps'].items():
                self._save_heatmap(heatmap, os.path.join(visual_dir, f'frame_{frame_idx}_heatmap.png'))
            
            # Save audio visualizations
            audio_dir = os.path.join(save_dir, 'audio')
            os.makedirs(audio_dir, exist_ok=True)
            
            self._save_spectrogram_visualization(
                results['audio']['visualizations']['mel_spectrogram'],
                os.path.join(audio_dir, 'mel_spectrogram_analysis.png')
            )
            
            self._save_spectrogram_visualization(
                results['audio']['visualizations']['mfcc'],
                os.path.join(audio_dir, 'mfcc_analysis.png')
            )
            
            # Save summary
            self._save_summary(results, os.path.join(save_dir, 'explanation_summary.txt'))
            
        except Exception as e:
            print(f"Failed to save explanations: {e}")
    
    def _save_heatmap(self, heatmap: np.ndarray, filepath: str):
        """Save heatmap as image"""
        try:
            # Apply colormap
            heatmap_colored = cv2.applyColorMap(
                (heatmap * 255).astype(np.uint8), 
                cv2.COLORMAP_JET
            )
            
            cv2.imwrite(filepath, heatmap_colored)
            
        except Exception as e:
            print(f"Failed to save heatmap: {e}")
    
    def _save_spectrogram_visualization(self, vis_data: Dict[str, Any], filepath: str):
        """Save spectrogram visualization"""
        try:
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))
            
            # Original spectrogram
            im1 = ax1.imshow(vis_data['original'], aspect='auto', origin='lower')
            ax1.set_title(f"{vis_data['title']} - Original")
            ax1.set_ylabel('Frequency Bins')
            plt.colorbar(im1, ax=ax1)
            
            # Importance map
            im2 = ax2.imshow(vis_data['importance'], aspect='auto', origin='lower', cmap='hot')
            ax2.set_title(f"{vis_data['title']} - Importance (LIME)")
            ax2.set_ylabel('Frequency Bins')
            plt.colorbar(im2, ax=ax2)
            
            # Overlay
            im3 = ax3.imshow(vis_data['overlay'], aspect='auto', origin='lower')
            ax3.set_title(f"{vis_data['title']} - Overlay")
            ax3.set_xlabel('Time Frames')
            ax3.set_ylabel('Frequency Bins')
            
            plt.tight_layout()
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"Failed to save spectrogram visualization: {e}")
    
    def _save_summary(self, results: Dict[str, Any], filepath: str):
        """Save explanation summary"""
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write("DEEPFAKE DETECTION EXPLANATION SUMMARY\n")
                f.write("=" * 50 + "\n\n")
                
                # Prediction
                pred = results['prediction']
                f.write(f"PREDICTION: {pred['class_name']}\n")
                f.write(f"Confidence: {pred['confidence']:.2%}\n\n")
                
                # Video info
                video_info = results['video_info']
                f.write(f"VIDEO INFO:\n")
                f.write(f"  Resolution: {video_info['resolution']}\n")
                f.write(f"  Frames: {video_info['num_frames']}\n")
                f.write(f"  Duration: {video_info['duration']:.2f}s\n\n")
                
                # Visual analysis
                visual = results['visual']
                f.write(f"VISUAL ANALYSIS:\n")
                f.write(f"  Frames analyzed: {visual['summary']['total_frames_analyzed']}\n")
                f.write(f"  Suspicious frames: {len(visual['summary']['suspicious_frames'])}\n")
                
                if visual['summary']['suspicious_frames']:
                    f.write(f"  Most suspicious frames:\n")
                    for frame_info in visual['summary']['suspicious_frames'][:5]:
                        f.write(f"    Frame {frame_info['frame_index']}: "
                               f"score={frame_info['suspicious_score']:.3f}\n")
                
                # Audio analysis
                audio = results['audio']
                if 'manipulation_areas' in audio:
                    mel_areas = audio['manipulation_areas']['mel_manipulation_regions']
                    mfcc_areas = audio['manipulation_areas']['mfcc_manipulation_regions']
                    
                    f.write(f"\nAUDIO ANALYSIS:\n")
                    f.write(f"  Mel spectrogram manipulation regions: {mel_areas['count']}\n")
                    f.write(f"  MFCC manipulation regions: {mfcc_areas['count']}\n")
                
        except Exception as e:
            print(f"Failed to save summary: {e}")
    
    def _create_fallback_explanations(self, video_path: str) -> Dict[str, Any]:
        """Create fallback explanations when everything fails"""
        return {
            'prediction': {
                'predicted_class': 0,
                'confidence': 0.5,
                'class_name': 'Unknown'
            },
            'visual': self._create_dummy_visual_explanation(),
            'audio': self._create_dummy_audio_explanation(),
            'video_info': {
                'path': video_path,
                'num_frames': 0,
                'duration': 0,
                'resolution': 'Unknown'
            }
        }
    
    def _create_dummy_visual_explanation(self) -> Dict[str, Any]:
        """Create dummy visual explanation"""
        return {
            'heatmaps': {},
            'summary': {
                'average_heatmap': np.ones((224, 224)) * 0.5,
                'max_heatmap': np.ones((224, 224)) * 0.5,
                'suspicious_frames': [],
                'total_frames_analyzed': 0
            }
        }
    
    def _create_dummy_audio_explanation(self) -> Dict[str, Any]:
        """Create dummy audio explanation"""
        return {
            'lime_results': {
                'mel_importance': np.zeros((128, 313)),
                'mfcc_importance': np.zeros((13, 313)),
                'original_prediction': {
                    'class': 0,
                    'confidence': 0.5,
                    'class_name': 'Unknown'
                }
            },
            'visualizations': {
                'mel_spectrogram': {
                    'original': np.zeros((128, 313)),
                    'importance': np.zeros((128, 313)),
                    'overlay': np.zeros((128, 313, 3)),
                    'title': 'Mel Spectrogram'
                },
                'mfcc': {
                    'original': np.zeros((13, 313)),
                    'importance': np.zeros((13, 313)),
                    'overlay': np.zeros((13, 313, 3)),
                    'title': 'MFCC'
                }
            },
            'manipulation_areas': {
                'mel_manipulation_regions': {'indices': [], 'count': 0, 'threshold': 0},
                'mfcc_manipulation_regions': {'indices': [], 'count': 0, 'threshold': 0}
            }
        }
    
    def cleanup(self):
        """Cleanup resources"""
        if hasattr(self.visual_explainer, 'cleanup'):
            self.visual_explainer.cleanup()

def create_comprehensive_explainability_tools(multimodal_model):
    """Create comprehensive explainability tools"""
    return ComprehensiveExplainability(multimodal_model)

def test_comprehensive_explainability():
    """Test the comprehensive explainability system"""
    try:
        from utils import create_inference_engine
        
        print("🧪 Testing Comprehensive Explainability")
        print("=" * 50)
        
        # Load model
        inference_engine = create_inference_engine('config.json')
        multimodal_model = inference_engine.model_manager.get_model('multimodal')
        
        # Create explainer
        explainer = create_comprehensive_explainability_tools(multimodal_model)
        
        # Test with video
        video_path = "demo_dataset/vid-1.mp4"
        results = explainer.explain_prediction(video_path, save_dir="test_explanations")
        
        print("✅ Comprehensive explainability test completed!")
        print(f"📊 Results:")
        print(f"  Prediction: {results['prediction']['class_name']}")
        print(f"  Confidence: {results['prediction']['confidence']:.2%}")
        print(f"  Visual frames analyzed: {results['visual']['summary']['total_frames_analyzed']}")
        print(f"  Suspicious frames: {len(results['visual']['summary']['suspicious_frames'])}")
        
        # Cleanup
        explainer.cleanup()
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    test_comprehensive_explainability()
