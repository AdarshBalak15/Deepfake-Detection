#!/usr/bin/env python3
"""
Final test script to verify the deepfake detection application works properly
"""

import os
import sys
import torch
import numpy as np
from utils import create_inference_engine

def test_application():
    """Test the complete application"""
    print("🧪 Testing Deepfake Detection Application")
    print("=" * 50)
    
    # Check if demo video exists
    demo_video = "demo_dataset/vid-1.mp4"
    if not os.path.exists(demo_video):
        print(f"❌ Demo video not found: {demo_video}")
        return False
    
    try:
        # Test model loading
        print("📦 Loading models...")
        inference_engine = create_inference_engine('config.json')
        print("✅ Models loaded successfully")
        
        # Test prediction
        print("🎬 Running prediction...")
        results = inference_engine.predict_video(
            video_path=demo_video,
            generate_explanations=True,
            save_explanations=True,
            output_dir="test_final_results"
        )
        
        # Display results
        print("\n🎭 PREDICTION RESULTS")
        print("-" * 30)
        print(f"Video: {os.path.basename(demo_video)}")
        print(f"Prediction: {results['class_name']}")
        print(f"Confidence: {results['confidence']:.2%}")
        print(f"Real Probability: {results['prediction_probabilities']['real']:.4f}")
        print(f"Deepfake Probability: {results['prediction_probabilities']['deepfake']:.4f}")
        
        # Check explanations
        if results.get('explanations'):
            print("\n🔍 EXPLANATIONS")
            print("-" * 20)
            if results['explanations'].get('visual'):
                visual_count = len(results['explanations']['visual'])
                print(f"✅ Visual explanations: {visual_count} frames analyzed")
            else:
                print("❌ Visual explanations failed")
                
            if results['explanations'].get('audio'):
                print("✅ Audio explanations generated")
            else:
                print("❌ Audio explanations failed")
        else:
            print("❌ No explanations generated")
        
        # Check saved files
        if os.path.exists("test_final_results"):
            files = os.listdir("test_final_results")
            print(f"\n📁 Saved files: {len(files)} files")
            for file in files:
                print(f"  - {file}")
        
        print("\n🎉 Application test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_application()
    sys.exit(0 if success else 1)
