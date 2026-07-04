#!/usr/bin/env python3
"""
Quick test script to verify tensor shapes and fix issues
"""

import torch
import numpy as np
import logging
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_tensor_shapes():
    """Test tensor shapes for the models"""
    logger.info("Testing tensor shapes...")
    
    try:
        # Create dummy data
        batch_size = 1
        num_frames = 300
        height, width = 224, 224
        mel_bins = 128
        mfcc_coeffs = 13
        time_frames = 313  # Typical for 10 seconds at 16kHz with hop_length=512
        
        # Create dummy tensors
        frames = torch.randn(batch_size, num_frames, 3, height, width)
        mel_spec = torch.randn(batch_size, mel_bins, time_frames)
        mfcc = torch.randn(batch_size, mfcc_coeffs, time_frames)
        
        logger.info(f"✅ Frame tensor shape: {frames.shape}")
        logger.info(f"✅ Mel spectrogram shape: {mel_spec.shape}")
        logger.info(f"✅ MFCC shape: {mfcc.shape}")
        
        # Test visual model
        from visual_model import create_visual_model
        visual_model = create_visual_model(device='cpu')
        
        with torch.no_grad():
            visual_output = visual_model(frames)
            logger.info(f"✅ Visual model output keys: {visual_output.keys()}")
            logger.info(f"✅ Visual features shape: {visual_output['visual_features'].shape}")
        
        # Test audio model
        from audio_model import create_audio_model
        audio_model = create_audio_model(device='cpu')
        
        with torch.no_grad():
            audio_output = audio_model(mel_spec, mfcc)
            logger.info(f"✅ Audio model output keys: {audio_output.keys()}")
            logger.info(f"✅ Audio features shape: {audio_output['audio_features'].shape}")
        
        # Test multimodal model
        from transformer_fusion import create_multimodal_model
        multimodal_model = create_multimodal_model(visual_model, audio_model, device='cpu')
        
        with torch.no_grad():
            multimodal_output = multimodal_model(frames, mel_spec, mfcc)
            logger.info(f"✅ Multimodal model output keys: {multimodal_output.keys()}")
            logger.info(f"✅ Fusion logits shape: {multimodal_output['fusion_logits'].shape}")
        
        logger.info("✅ All tensor shape tests passed!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Tensor shape test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_audio_processing():
    """Test audio processing with dummy data"""
    logger.info("Testing audio processing...")
    
    try:
        from utils import VideoProcessor
        
        # Create dummy audio
        sample_rate = 16000
        duration = 10  # seconds
        audio = np.random.randn(sample_rate * duration).astype(np.float32)
        
        processor = VideoProcessor()
        
        # Test mel spectrogram extraction
        mel_spec = processor._extract_mel_spectrogram(audio)
        logger.info(f"✅ Mel spectrogram shape: {mel_spec.shape}")
        
        # Test MFCC extraction
        mfcc = processor._extract_mfcc(audio)
        logger.info(f"✅ MFCC shape: {mfcc.shape}")
        
        # Test tensor conversion
        mel_tensor = torch.FloatTensor(mel_spec)
        mfcc_tensor = torch.FloatTensor(mfcc)
        
        if len(mel_tensor.shape) == 2:
            mel_tensor = mel_tensor.unsqueeze(0)
        if len(mfcc_tensor.shape) == 2:
            mfcc_tensor = mfcc_tensor.unsqueeze(0)
        
        logger.info(f"✅ Mel tensor shape: {mel_tensor.shape}")
        logger.info(f"✅ MFCC tensor shape: {mfcc_tensor.shape}")
        
        logger.info("✅ Audio processing tests passed!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Audio processing test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function"""
    logger.info("🧪 Tensor Shape and Processing Tests")
    logger.info("=" * 50)
    
    tests = [
        ("Tensor Shape Test", test_tensor_shapes),
        ("Audio Processing Test", test_audio_processing)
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
    
    logger.info("\n" + "=" * 50)
    logger.info(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 All tests passed! Tensor shapes are correct.")
        logger.info("\n🚀 You can now try running the demo again:")
        logger.info("   python demo.py")
    else:
        logger.error("⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
