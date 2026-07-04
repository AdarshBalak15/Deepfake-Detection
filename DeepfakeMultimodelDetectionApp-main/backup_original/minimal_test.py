#!/usr/bin/env python3
"""
Minimal test to verify the application works
"""

import sys
import os

def test_basic_imports():
    """Test basic imports"""
    try:
        print("Testing basic imports...")
        
        # Test core modules
        import numpy as np
        print("✅ NumPy imported")
        
        import cv2
        print("✅ OpenCV imported")
        
        import librosa
        print("✅ Librosa imported")
        
        # Test our modules
        from data_preprocessing import VideoPreprocessor
        print("✅ Data preprocessing imported")
        
        from visual_model import create_visual_model
        print("✅ Visual model imported")
        
        from audio_model import create_audio_model
        print("✅ Audio model imported")
        
        return True
        
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

def test_video_processing():
    """Test video processing with dummy data"""
    try:
        print("\nTesting video processing...")
        
        from data_preprocessing import VideoPreprocessor
        import numpy as np
        
        # Create dummy video data
        processor = VideoPreprocessor()
        
        # Test audio feature extraction
        dummy_audio = np.random.randn(16000 * 5).astype(np.float32)
        
        mel_spec = processor._extract_mel_spectrogram(dummy_audio)
        mfcc = processor._extract_mfcc(dummy_audio)
        
        print(f"✅ Mel spectrogram shape: {mel_spec.shape}")
        print(f"✅ MFCC shape: {mfcc.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Video processing error: {e}")
        return False

def main():
    """Main test function"""
    print("🧪 Minimal Deepfake Detection Test")
    print("=" * 40)
    
    tests = [
        ("Basic Imports", test_basic_imports),
        ("Video Processing", test_video_processing)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n🔍 Running {test_name}...")
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} FAILED with exception: {e}")
    
    print("\n" + "=" * 40)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 Basic functionality is working!")
        print("\n🚀 You can now try:")
        print("   1. Launch web app: python cli.py web")
        print("   2. Analyze a video: python cli.py predict your_video.mp4")
    else:
        print("⚠️  Some basic tests failed.")
        print("Try reinstalling dependencies: pip install -r requirements.txt")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
