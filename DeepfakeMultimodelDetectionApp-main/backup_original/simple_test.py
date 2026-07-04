#!/usr/bin/env python3
"""
Simple test with fewer frames to avoid timeout
"""

import torch
import numpy as np
from utils import create_inference_engine

def simple_test():
    """Simple test with limited frames"""
    print("🧪 Simple Deepfake Detection Test")
    print("=" * 40)
    
    try:
        # Load inference engine
        print("📦 Loading models...")
        inference_engine = create_inference_engine('config.json')
        
        # Process video
        video_path = "demo_dataset/vid-1.mp4"
        print(f"📹 Processing video: {video_path}")
        
        video_data = inference_engine.video_processor.process_video(video_path)
        
        # Limit frames to avoid timeout
        frames = video_data['frames'][:10]  # Only first 10 frames
        mel_spec = video_data['mel_spectrogram']
        mfcc = video_data['mfcc']
        
        print(f"📊 Using {len(frames)} frames for testing")
        
        # Convert to tensors
        frames_tensor = torch.FloatTensor(frames).permute(0, 3, 1, 2).unsqueeze(0) / 255.0
        
        if len(mel_spec.shape) == 2:
            mel_spec_tensor = torch.FloatTensor(mel_spec).unsqueeze(0)
        else:
            mel_spec_tensor = torch.FloatTensor(mel_spec)
        
        if len(mfcc.shape) == 2:
            mfcc_tensor = torch.FloatTensor(mfcc).unsqueeze(0)
        else:
            mfcc_tensor = torch.FloatTensor(mfcc)
        
        print(f"🔢 Tensor shapes:")
        print(f"  Frames: {frames_tensor.shape}")
        print(f"  Mel spec: {mel_spec_tensor.shape}")
        print(f"  MFCC: {mfcc_tensor.shape}")
        
        # Move to device
        frames_tensor = frames_tensor.to(inference_engine.model_manager.device)
        mel_spec_tensor = mel_spec_tensor.to(inference_engine.model_manager.device)
        mfcc_tensor = mfcc_tensor.to(inference_engine.model_manager.device)
        
        # Get multimodal model
        multimodal_model = inference_engine.model_manager.get_model('multimodal')
        
        # Test prediction
        print("🎯 Running prediction...")
        with torch.no_grad():
            prediction = multimodal_model.predict(frames_tensor, mel_spec_tensor, mfcc_tensor)
            predicted_class = prediction.argmax(dim=1).item()
            confidence = prediction[0, predicted_class].item()
        
        print(f"\n🎭 RESULTS:")
        print(f"  Prediction: {'Deepfake' if predicted_class == 1 else 'Real'}")
        print(f"  Confidence: {confidence:.2%}")
        print(f"  Real Probability: {prediction[0, 0].item():.4f}")
        print(f"  Deepfake Probability: {prediction[0, 1].item():.4f}")
        
        print("\n✅ Test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    simple_test()
