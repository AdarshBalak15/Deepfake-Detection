#!/usr/bin/env python3
"""
Test script for Deepfake Multimodal Detection Application
"""

import sys
import os
import torch
import numpy as np
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_imports():
    """Test if all required modules can be imported"""
    logger.info("Testing imports...")
    
    try:
        # Test core dependencies
        import torch
        import torchvision
        import torchaudio
        import cv2
        import librosa
        import streamlit
        import plotly
        import lime
        import timm
        import transformers
        logger.info("✅ Core dependencies imported successfully")
        
        # Test our modules
        from data_preprocessing import VideoPreprocessor, AudioFeatureExtractor
        from visual_model import create_visual_model
        from audio_model import create_audio_model
        from transformer_fusion import create_multimodal_model
        from explainability import create_explainability_tools
        from utils import create_model_manager, create_inference_engine
        logger.info("✅ Application modules imported successfully")
        
        return True
        
    except ImportError as e:
        logger.error(f"❌ Import error: {e}")
        return False

def test_device():
    """Test device availability"""
    logger.info("Testing device availability...")
    
    if torch.cuda.is_available():
        logger.info(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
        logger.info(f"   CUDA version: {torch.version.cuda}")
        logger.info(f"   GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        logger.info("⚠️  CUDA not available, using CPU")
    
    logger.info(f"PyTorch version: {torch.__version__}")
    return True

def test_model_creation():
    """Test model creation"""
    logger.info("Testing model creation...")
    
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Create visual model
        from visual_model import create_visual_model
        visual_model = create_visual_model(device=device)
        logger.info("✅ Visual model created successfully")
        
        # Create audio model
        from audio_model import create_audio_model
        audio_model = create_audio_model(device=device)
        logger.info("✅ Audio model created successfully")
        
        # Create multimodal model
        from transformer_fusion import create_multimodal_model
        multimodal_model = create_multimodal_model(visual_model, audio_model, device=device)
        logger.info("✅ Multimodal model created successfully")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Model creation error: {e}")
        return False

def test_data_processing():
    """Test data processing capabilities"""
    logger.info("Testing data processing...")
    
    try:
        from data_preprocessing import VideoPreprocessor, AudioFeatureExtractor
        
        # Test video preprocessor
        preprocessor = VideoPreprocessor()
        logger.info("✅ Video preprocessor created")
        
        # Test audio feature extractor
        audio_extractor = AudioFeatureExtractor()
        logger.info("✅ Audio feature extractor created")
        
        # Test with dummy data
        dummy_audio = np.random.randn(16000 * 5)  # 5 seconds
        mel_spec = audio_extractor.extract_mel_spectrogram(dummy_audio)
        mfcc = audio_extractor.extract_mfcc(dummy_audio)
        
        logger.info(f"✅ Mel spectrogram shape: {mel_spec.shape}")
        logger.info(f"✅ MFCC shape: {mfcc.shape}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Data processing error: {e}")
        return False

def test_explainability():
    """Test explainability tools"""
    logger.info("Testing explainability tools...")
    
    try:
        from explainability import GradCAMPlusPlus, VisualExplainability, AudioExplainability
        
        logger.info("✅ Explainability modules imported")
        
        # Test GradCAM++ creation (without actual model)
        logger.info("✅ GradCAM++ class available")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Explainability error: {e}")
        return False

def test_configuration():
    """Test configuration management"""
    logger.info("Testing configuration...")
    
    try:
        from utils import ConfigManager
        
        config_manager = ConfigManager()
        logger.info("✅ Configuration manager created")
        
        # Test config operations
        device = config_manager.get('device', 'auto')
        max_frames = config_manager.get('processing.max_frames', 300)
        
        logger.info(f"✅ Device setting: {device}")
        logger.info(f"✅ Max frames: {max_frames}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Configuration error: {e}")
        return False

def main():
    """Run all tests"""
    logger.info("🧪 Starting Deepfake Detection Application Tests")
    logger.info("=" * 60)
    
    tests = [
        ("Import Test", test_imports),
        ("Device Test", test_device),
        ("Model Creation Test", test_model_creation),
        ("Data Processing Test", test_data_processing),
        ("Explainability Test", test_explainability),
        ("Configuration Test", test_configuration)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        logger.info(f"\n🔍 Running {test_name}...")
        try:
            if test_func():
                passed += 1
                logger.info(f"✅ {test_name} PASSED")
            else:
                logger.error(f"❌ {test_name} FAILED")
        except Exception as e:
            logger.error(f"❌ {test_name} FAILED with exception: {e}")
    
    logger.info("\n" + "=" * 60)
    logger.info(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 All tests passed! Application is ready to use.")
        logger.info("\n🚀 Next steps:")
        logger.info("   1. Run web app: python cli.py web")
        logger.info("   2. Analyze video: python cli.py predict video.mp4")
        logger.info("   3. Check README.md for detailed usage instructions")
    else:
        logger.error("⚠️  Some tests failed. Please check the errors above.")
        logger.info("\n🔧 Troubleshooting:")
        logger.info("   1. Ensure all dependencies are installed: pip install -r requirements.txt")
        logger.info("   2. Check Python version compatibility")
        logger.info("   3. Verify CUDA installation if using GPU")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
