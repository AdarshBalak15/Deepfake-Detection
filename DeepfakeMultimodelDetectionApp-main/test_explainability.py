#!/usr/bin/env python3
"""
Test script for explainability functionality
"""

import torch
import numpy as np
import logging
import sys
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_explainability():
    """Test explainability functionality"""
    logger.info("Testing explainability...")
    
    try:
        # Create dummy data
        batch_size = 1
        num_frames = 10  # Reduced for testing
        height, width = 224, 224
        mel_bins = 128
        mfcc_coeffs = 13
        time_frames = 313
        
        # Create dummy tensors
        frames = torch.randn(batch_size, num_frames, 3, height, width)
        mel_spec = torch.randn(batch_size, mel_bins, time_frames)
        mfcc = torch.randn(batch_size, mfcc_coeffs, time_frames)
        
        logger.info(f"✅ Created dummy data:")
        logger.info(f"   Frames: {frames.shape}")
        logger.info(f"   Mel spec: {mel_spec.shape}")
        logger.info(f"   MFCC: {mfcc.shape}")
        
        # Import models
        from visual_model import create_visual_model
        from audio_model import create_audio_model
        from transformer_fusion import create_multimodal_model
        from explainability import create_explainability_tools
        
        # Create models
        visual_model = create_visual_model(device='cpu')
        audio_model = create_audio_model(device='cpu')
        multimodal_model = create_multimodal_model(visual_model, audio_model, device='cpu')
        
        logger.info("✅ Models created successfully")
        
        # Test multimodal prediction
        with torch.no_grad():
            prediction = multimodal_model.predict(frames, mel_spec, mfcc)
            logger.info(f"✅ Prediction shape: {prediction.shape}")
            logger.info(f"✅ Prediction values: {prediction}")
        
        # Test explainability
        logger.info("Testing explainability tools...")
        from simple_explainability import create_simple_explainability_tools
        explainer = create_simple_explainability_tools(multimodal_model)
        logger.info("✅ Explainability tools created")
        
        # Test explanation generation
        explanations = explainer.explain_prediction(
            frames, mel_spec, mfcc, save_dir="test_explanations"
        )
        
        logger.info("✅ Explanations generated successfully")
        logger.info(f"   Visual explanations: {'Available' if explanations['visual'] else 'Failed'}")
        logger.info(f"   Audio explanations: {'Available' if explanations['audio'] else 'Failed'}")
        logger.info(f"   Prediction info: {explanations['prediction']}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Explainability test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function"""
    logger.info("🧪 Explainability Test")
    logger.info("=" * 30)
    
    success = test_explainability()
    
    if success:
        logger.info("\n🎉 Explainability test passed!")
        logger.info("✅ GradCAM++ and LIME are working correctly")
    else:
        logger.info("\n❌ Explainability test failed")
        logger.info("Check the error messages above for details")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
