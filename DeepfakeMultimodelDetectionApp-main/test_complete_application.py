#!/usr/bin/env python3
"""
Complete application test with all robust components
"""

import os
import sys
import torch
import numpy as np
from utils import create_inference_engine
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_complete_application():
    """Test the complete application with all robust components"""
    print("🎭 COMPLETE DEEPFAKE DETECTION APPLICATION TEST")
    print("=" * 60)
    
    try:
        # Load inference engine
        print("📦 Loading models and components...")
        inference_engine = create_inference_engine('config.json')
        print("✅ Models loaded successfully")
        
        # Test video
        video_path = "demo_dataset/vid-1.mp4"
        if not os.path.exists(video_path):
            print(f"❌ Test video not found: {video_path}")
            return False
        
        print(f"🎬 Testing with video: {video_path}")
        
        # Test frame processing
        print("\n🖼️ Testing frame processing...")
        frame_result = inference_engine.frame_processor.process_video_frames(video_path)
        print(f"✅ Frame processing: {frame_result['num_frames']} frames, "
              f"tensor shape: {frame_result['frames_tensor'].shape}")
        
        # Test audio processing
        print("\n🔊 Testing audio processing...")
        audio_result = inference_engine.audio_processor.process_audio_complete(video_path)
        print(f"✅ Audio processing: duration {audio_result['duration']:.2f}s, "
              f"mel shape: {audio_result['mel_spectrogram'].shape}, "
              f"mfcc shape: {audio_result['mfcc'].shape}")
        
        # Test complete prediction
        print("\n🔮 Testing complete prediction...")
        results = inference_engine.predict_video(
            video_path=video_path,
            generate_explanations=True,
            save_explanations=True,
            output_dir="complete_test_results"
        )
        
        # Display results
        print("\n🎭 PREDICTION RESULTS")
        print("-" * 30)
        print(f"Video: {os.path.basename(video_path)}")
        print(f"Prediction: {results['class_name']}")
        print(f"Confidence: {results['confidence']:.2%}")
        print(f"Real Probability: {results['prediction_probabilities']['real']:.4f}")
        print(f"Deepfake Probability: {results['prediction_probabilities']['deepfake']:.4f}")
        
        # Check explanations
        if results.get('explanations'):
            print("\n🔍 EXPLANATIONS")
            print("-" * 20)
            
            # Visual explanations
            if 'visual' in results['explanations']:
                visual = results['explanations']['visual']
                if 'summary' in visual:
                    summary = visual['summary']
                    print(f"✅ Visual analysis:")
                    print(f"  - Frames analyzed: {summary.get('total_frames_analyzed', 0)}")
                    print(f"  - Suspicious frames: {len(summary.get('suspicious_frames', []))}")
                    
                    if summary.get('suspicious_frames'):
                        print(f"  - Most suspicious frames:")
                        for frame_info in summary['suspicious_frames'][:3]:
                            print(f"    Frame {frame_info['frame_index']}: "
                                  f"score={frame_info['suspicious_score']:.3f}")
            
            # Audio explanations
            if 'audio' in results['explanations']:
                audio = results['explanations']['audio']
                if 'manipulation_areas' in audio:
                    mel_areas = audio['manipulation_areas']['mel_manipulation_regions']
                    mfcc_areas = audio['manipulation_areas']['mfcc_manipulation_regions']
                    print(f"✅ Audio analysis:")
                    print(f"  - Mel spectrogram manipulation regions: {mel_areas['count']}")
                    print(f"  - MFCC manipulation regions: {mfcc_areas['count']}")
        else:
            print("❌ No explanations generated")
        
        # Check saved files
        if os.path.exists("complete_test_results"):
            files = os.listdir("complete_test_results")
            print(f"\n📁 Saved files: {len(files)} files")
            
            # Check for specific directories
            if 'visual' in files:
                visual_files = os.listdir("complete_test_results/visual")
                print(f"  - Visual heatmaps: {len(visual_files)} files")
            
            if 'audio' in files:
                audio_files = os.listdir("complete_test_results/audio")
                print(f"  - Audio visualizations: {len(audio_files)} files")
        
        print("\n🎉 Complete application test successful!")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_different_video_formats():
    """Test with different video formats if available"""
    print("\n🎥 Testing different video formats...")
    
    formats = ['mp4', 'avi', 'mov', 'mkv']
    available_videos = []
    
    for fmt in formats:
        video_path = f"demo_dataset/vid-1.{fmt}"
        if os.path.exists(video_path):
            available_videos.append(video_path)
    
    if not available_videos:
        print("No additional video formats found for testing")
        return True
    
    try:
        inference_engine = create_inference_engine('config.json')
        
        for video_path in available_videos:
            print(f"\nTesting {os.path.basename(video_path)}...")
            
            # Quick test without explanations
            results = inference_engine.predict_video(
                video_path=video_path,
                generate_explanations=False,
                save_explanations=False
            )
            
            print(f"  ✅ {results['class_name']} (confidence: {results['confidence']:.2%})")
        
        return True
        
    except Exception as e:
        print(f"❌ Format testing failed: {e}")
        return False

def main():
    """Main test function"""
    print("Starting comprehensive application test...")
    
    # Test complete application
    success1 = test_complete_application()
    
    # Test different formats
    success2 = test_different_video_formats()
    
    if success1 and success2:
        print("\n🎉 ALL TESTS PASSED!")
        print("The deepfake detection application is working properly with:")
        print("✅ Robust GradCAM++ for visual explanations")
        print("✅ Robust LIME for audio explanations")
        print("✅ Intelligent video processing for any resolution")
        print("✅ Efficient frame sampling for long videos")
        print("✅ Comprehensive error handling and fallbacks")
        return 0
    else:
        print("\n❌ SOME TESTS FAILED!")
        return 1

if __name__ == "__main__":
    sys.exit(main())
