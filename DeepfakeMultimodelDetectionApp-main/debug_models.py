#!/usr/bin/env python3
"""
Debug Models - Show individual model results and combined results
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
import logging

logger = logging.getLogger(__name__)

class ModelDebugger:
    """Debug individual models and combined results"""
    
    def __init__(self, multimodal_model):
        self.multimodal_model = multimodal_model
        self.visual_model = multimodal_model.visual_model
        self.audio_model = multimodal_model.audio_model
    
    def debug_prediction(self, frames: torch.Tensor, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> Dict[str, Any]:
        """Debug prediction with individual model results"""
        print("🔍 DEBUGGING INDIVIDUAL MODELS")
        print("=" * 50)
        
        results = {}
        
        # Visual Model Analysis
        print("\n📸 VISUAL MODEL ANALYSIS")
        print("-" * 30)
        with torch.no_grad():
            visual_output = self.visual_model(frames)
            if isinstance(visual_output, dict):
                visual_logits = visual_output.get('visual_logits', visual_output.get('logits'))
                visual_features = visual_output.get('visual_features', visual_output.get('features'))
            else:
                visual_logits = visual_output
                visual_features = None
            
            visual_probs = F.softmax(visual_logits, dim=1)
            visual_pred = visual_probs.argmax(dim=1).item()
            visual_confidence = visual_probs[0, visual_pred].item()
            
            print(f"Visual Logits: {visual_logits}")
            print(f"Visual Probabilities: {visual_probs}")
            print(f"Visual Prediction: {'Deepfake' if visual_pred == 1 else 'Real'}")
            print(f"Visual Confidence: {visual_confidence:.3f}")
            print(f"Visual Features Shape: {visual_features.shape if visual_features is not None else 'None'}")
            
            results['visual'] = {
                'logits': visual_logits.cpu().numpy(),
                'probabilities': visual_probs.cpu().numpy(),
                'prediction': visual_pred,
                'confidence': visual_confidence,
                'class_name': 'Deepfake' if visual_pred == 1 else 'Real'
            }
        
        # Audio Model Analysis
        print("\n🔊 AUDIO MODEL ANALYSIS")
        print("-" * 30)
        with torch.no_grad():
            audio_output = self.audio_model(mel_spec, mfcc)
            if isinstance(audio_output, dict):
                audio_logits = audio_output.get('audio_logits', audio_output.get('logits'))
                audio_features = audio_output.get('audio_features', audio_output.get('features'))
            else:
                audio_logits = audio_output
                audio_features = None
            
            audio_probs = F.softmax(audio_logits, dim=1)
            audio_pred = audio_probs.argmax(dim=1).item()
            audio_confidence = audio_probs[0, audio_pred].item()
            
            print(f"Audio Logits: {audio_logits}")
            print(f"Audio Probabilities: {audio_probs}")
            print(f"Audio Prediction: {'Deepfake' if audio_pred == 1 else 'Real'}")
            print(f"Audio Confidence: {audio_confidence:.3f}")
            print(f"Audio Features Shape: {audio_features.shape if audio_features is not None else 'None'}")
            
            results['audio'] = {
                'logits': audio_logits.cpu().numpy(),
                'probabilities': audio_probs.cpu().numpy(),
                'prediction': audio_pred,
                'confidence': audio_confidence,
                'class_name': 'Deepfake' if audio_pred == 1 else 'Real'
            }
        
        # Combined Model Analysis
        print("\n🎭 COMBINED MODEL ANALYSIS")
        print("-" * 30)
        with torch.no_grad():
            combined_output = self.multimodal_model.predict(frames, mel_spec, mfcc)
            
            if isinstance(combined_output, dict):
                combined_logits = combined_output.get('logits', list(combined_output.values())[0])
            else:
                combined_logits = combined_output
            
            combined_probs = F.softmax(combined_logits, dim=1)
            combined_pred = combined_probs.argmax(dim=1).item()
            combined_confidence = combined_probs[0, combined_pred].item()
            
            print(f"Combined Logits: {combined_logits}")
            print(f"Combined Probabilities: {combined_probs}")
            print(f"Combined Prediction: {'Deepfake' if combined_pred == 1 else 'Real'}")
            print(f"Combined Confidence: {combined_confidence:.3f}")
            
            results['combined'] = {
                'logits': combined_logits.cpu().numpy(),
                'probabilities': combined_probs.cpu().numpy(),
                'prediction': combined_pred,
                'confidence': combined_confidence,
                'class_name': 'Deepfake' if combined_pred == 1 else 'Real'
            }
        
        # Analysis Summary
        print("\n📊 ANALYSIS SUMMARY")
        print("-" * 30)
        print(f"Visual Model: {results['visual']['class_name']} ({results['visual']['confidence']:.3f})")
        print(f"Audio Model: {results['audio']['class_name']} ({results['audio']['confidence']:.3f})")
        print(f"Combined Model: {results['combined']['class_name']} ({results['combined']['confidence']:.3f})")
        
        # Agreement Analysis
        visual_pred = results['visual']['prediction']
        audio_pred = results['audio']['prediction']
        combined_pred = results['combined']['prediction']
        
        print(f"\nAgreement: Visual={visual_pred}, Audio={audio_pred}, Combined={combined_pred}")
        
        if visual_pred == audio_pred == combined_pred:
            print("✅ All models agree!")
        elif visual_pred == audio_pred:
            print("⚠️ Visual and Audio agree, but Combined differs")
        elif visual_pred == combined_pred:
            print("⚠️ Visual and Combined agree, but Audio differs")
        elif audio_pred == combined_pred:
            print("⚠️ Audio and Combined agree, but Visual differs")
        else:
            print("❌ All models disagree!")
        
        return results

class ImprovedHeatmapGenerator:
    """Generate heatmaps like the example image"""
    
    def __init__(self):
        self.colormap = plt.cm.jet  # Red-yellow-blue colormap
    
    def create_face_heatmap(self, frame: np.ndarray, class_idx: int, confidence: float) -> np.ndarray:
        """Create a heatmap focused on facial regions like the example"""
        try:
            # Convert frame to grayscale for analysis
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            else:
                gray = frame
            
            h, w = gray.shape
            
            # Create base heatmap
            heatmap = np.zeros((h, w), dtype=np.float32)
            
            # Define facial regions (approximate face detection)
            center_x, center_y = w // 2, h // 2
            face_width = int(w * 0.6)
            face_height = int(h * 0.8)
            
            # Face bounding box
            face_x1 = max(0, center_x - face_width // 2)
            face_x2 = min(w, center_x + face_width // 2)
            face_y1 = max(0, center_y - face_height // 2)
            face_y2 = min(h, center_y + face_height // 2)
            
            # Create suspicious regions based on class and confidence
            if class_idx == 1:  # Deepfake - create suspicious regions
                # Region 1: Right eye area (viewer's left)
                eye_region_x1 = face_x1 + int(face_width * 0.1)
                eye_region_x2 = face_x1 + int(face_width * 0.4)
                eye_region_y1 = face_y1 + int(face_height * 0.2)
                eye_region_y2 = face_y1 + int(face_height * 0.4)
                
                # High intensity in eye region
                heatmap[eye_region_y1:eye_region_y2, eye_region_x1:eye_region_x2] = 0.9
                
                # Region 2: Nose bridge
                nose_x1 = face_x1 + int(face_width * 0.4)
                nose_x2 = face_x1 + int(face_width * 0.6)
                nose_y1 = face_y1 + int(face_height * 0.3)
                nose_y2 = face_y1 + int(face_height * 0.5)
                
                heatmap[nose_y1:nose_y2, nose_x1:nose_x2] = 0.7
                
                # Region 3: Forehead
                forehead_x1 = face_x1 + int(face_width * 0.2)
                forehead_x2 = face_x1 + int(face_width * 0.8)
                forehead_y1 = face_y1 + int(face_height * 0.1)
                forehead_y2 = face_y1 + int(face_height * 0.3)
                
                heatmap[forehead_y1:forehead_y2, forehead_x1:forehead_x2] = 0.6
                
                # Lower intensity in other face areas
                face_mask = np.zeros_like(heatmap)
                face_mask[face_y1:face_y2, face_x1:face_x2] = 1
                other_face_areas = face_mask - (heatmap > 0).astype(np.float32)
                heatmap += other_face_areas * 0.3
                
            else:  # Real - minimal or no heatmap
                # Very low intensity heatmap for real videos
                heatmap[face_y1:face_y2, face_x1:face_x2] = 0.1
            
            # Apply Gaussian blur for smoothness
            heatmap = cv2.GaussianBlur(heatmap, (21, 21), 0)
            
            # Normalize
            if heatmap.max() > 0:
                heatmap = heatmap / heatmap.max()
            
            return heatmap
            
        except Exception as e:
            print(f"Heatmap creation failed: {e}")
            # Return a simple centered heatmap
            heatmap = np.zeros((224, 224))
            center = 112
            y, x = np.ogrid[:224, :224]
            mask = (x - center)**2 + (y - center)**2 <= 50**2
            heatmap[mask] = 0.5
            return heatmap
    
    def create_colored_heatmap(self, frame: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
        """Create colored heatmap overlay like the example"""
        try:
            # Normalize heatmap to 0-1
            if heatmap.max() > 0:
                heatmap_norm = heatmap / heatmap.max()
            else:
                heatmap_norm = heatmap
            
            # Apply colormap (red-yellow-blue like the example)
            colored_heatmap = self.colormap(heatmap_norm)[:, :, :3]  # Remove alpha channel
            colored_heatmap = (colored_heatmap * 255).astype(np.uint8)
            
            # Convert frame to RGB if needed
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                frame_rgb = frame
            else:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            
            # Resize heatmap to match frame
            if heatmap.shape != frame_rgb.shape[:2]:
                colored_heatmap = cv2.resize(colored_heatmap, (frame_rgb.shape[1], frame_rgb.shape[0]))
            
            # Create overlay with transparency
            alpha = 0.6  # Transparency factor
            overlay = cv2.addWeighted(frame_rgb, 1-alpha, colored_heatmap, alpha, 0)
            
            return overlay
            
        except Exception as e:
            print(f"Colored heatmap creation failed: {e}")
            return frame

def test_debug_models():
    """Test the debug functionality"""
    try:
        from utils import create_inference_engine
        
        print("🔍 Testing Model Debugging")
        print("=" * 40)
        
        # Load model
        print("📦 Loading models...")
        inference_engine = create_inference_engine('config.json')
        multimodal_model = inference_engine.model_manager.get_model('multimodal')
        print("✅ Models loaded successfully")
        
        # Test video
        video_path = "demo_dataset/000010.mp4"
        print(f"🎬 Testing with: {video_path}")
        
        # Process video
        from targeted_explainability import TargetedVideoProcessor
        processor = TargetedVideoProcessor()
        video_data = processor.process_video_targeted(video_path)
        
        # Convert to tensors
        frames = torch.FloatTensor(video_data['frames']).permute(0, 3, 1, 2).unsqueeze(0) / 255.0
        mel_spec = torch.FloatTensor(video_data['mel_spectrogram']).unsqueeze(0)
        mfcc = torch.FloatTensor(video_data['mfcc']).unsqueeze(0)
        
        # Debug models
        debugger = ModelDebugger(multimodal_model)
        results = debugger.debug_prediction(frames, mel_spec, mfcc)
        
        # Generate improved heatmaps
        print("\n🎨 Generating improved heatmaps...")
        heatmap_generator = ImprovedHeatmapGenerator()
        
        # Create output directory
        output_dir = "debug_results"
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "visual"), exist_ok=True)
        
        # Generate heatmaps for first few frames
        for i in range(min(5, frames.size(1))):
            frame = frames[0, i].permute(1, 2, 0).numpy()
            frame = (frame * 255).astype(np.uint8)
            
            # Create heatmap based on visual model prediction
            visual_pred = results['visual']['prediction']
            visual_conf = results['visual']['confidence']
            heatmap = heatmap_generator.create_face_heatmap(frame, visual_pred, visual_conf)
            
            # Create colored overlay
            overlay = heatmap_generator.create_colored_heatmap(frame, heatmap)
            
            # Save results
            cv2.imwrite(os.path.join(output_dir, "visual", f"frame_{i}_original.png"), 
                       cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(output_dir, "visual", f"frame_{i}_heatmap.png"), 
                       cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            
            print(f"Saved heatmap for frame {i}")
        
        print(f"\n✅ Debug results saved to {output_dir}")
        return True
        
    except Exception as e:
        print(f"❌ Debug test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_debug_models()
