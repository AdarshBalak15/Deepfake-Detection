#!/usr/bin/env python3
"""
Debug script to check tensor shapes and fix issues
"""

import torch
import numpy as np
from data_preprocessing import VideoPreprocessor
from utils import create_inference_engine

def debug_tensor_shapes():
    """Debug tensor shapes throughout the pipeline"""
    print("🔍 Debugging Tensor Shapes")
    print("=" * 40)
    
    # Initialize inference engine
    print("📦 Loading inference engine...")
    inference_engine = create_inference_engine('config.json')
    
    # Process video using the correct method
    video_path = "demo_dataset/vid-1.mp4"
    print(f"📹 Processing video: {video_path}")
    
    try:
        # Use the VideoProcessor from inference engine
        video_data = inference_engine.video_processor.process_video(video_path)
        
        print("\n📊 Video Data Shapes:")
        print(f"Frames shape: {video_data['frames'].shape}")
        print(f"Mel spectrogram shape: {video_data['mel_spectrogram'].shape}")
        print(f"MFCC shape: {video_data['mfcc'].shape}")
        
        # Convert to tensors as done in predict_video
        frames_tensor = torch.FloatTensor(video_data['frames']).permute(0, 3, 1, 2).unsqueeze(0) / 255.0
        
        # Ensure mel spectrogram has correct shape (batch_size, mel_bins, time_frames)
        mel_spec = video_data['mel_spectrogram']
        if len(mel_spec.shape) == 2:
            mel_spec_tensor = torch.FloatTensor(mel_spec).unsqueeze(0)
        else:
            mel_spec_tensor = torch.FloatTensor(mel_spec)
        
        # Ensure MFCC has correct shape (batch_size, n_mfcc, time_frames)
        mfcc = video_data['mfcc']
        if len(mfcc.shape) == 2:
            mfcc_tensor = torch.FloatTensor(mfcc).unsqueeze(0)
        else:
            mfcc_tensor = torch.FloatTensor(mfcc)
        
        print(f"\n🔢 Tensor Shapes:")
        print(f"Frames tensor: {frames_tensor.shape}")
        print(f"Mel spec tensor: {mel_spec_tensor.shape}")
        print(f"MFCC tensor: {mfcc_tensor.shape}")
        
        # Test individual models
        print("\n🧪 Testing Individual Models:")
        
        multimodal_model = inference_engine.model_manager.get_model('multimodal')
        
        # Test visual model
        print("Testing visual model...")
        try:
            visual_output = multimodal_model.visual_model(frames_tensor)
            print(f"✅ Visual model output: {visual_output.shape}")
        except Exception as e:
            print(f"❌ Visual model failed: {e}")
        
        # Test audio model
        print("Testing audio model...")
        try:
            audio_output = multimodal_model.audio_model(mel_spec_tensor, mfcc_tensor)
            print(f"✅ Audio model output: {audio_output.shape}")
        except Exception as e:
            print(f"❌ Audio model failed: {e}")
        
        return True
        
    except Exception as e:
        print(f"❌ Debug failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    debug_tensor_shapes()
