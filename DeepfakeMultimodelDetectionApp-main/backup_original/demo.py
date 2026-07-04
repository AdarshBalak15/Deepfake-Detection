#!/usr/bin/env python3
"""
Demo script for Deepfake Multimodal Detection Application
Creates sample data and demonstrates the application functionality
"""

import os
import sys
import numpy as np
import cv2
import torch
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_video(output_path: str, duration: int = 5, fps: int = 30):
    """Create a sample video for testing"""
    logger.info(f"Creating sample video: {output_path}")
    
    # Video properties
    width, height = 224, 224
    total_frames = duration * fps
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Generate frames
    for frame_idx in range(total_frames):
        # Create a simple pattern that changes over time
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Add some visual content
        center_x = width // 2
        center_y = height // 2
        
        # Moving circle
        radius = 30 + int(20 * np.sin(frame_idx * 0.1))
        cv2.circle(frame, (center_x, center_y), radius, (255, 255, 255), -1)
        
        # Add text
        text = f"Frame {frame_idx}"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Add timestamp
        timestamp = f"Time: {frame_idx / fps:.1f}s"
        cv2.putText(frame, timestamp, (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        out.write(frame)
    
    out.release()
    logger.info(f"✅ Sample video created: {output_path}")

def create_sample_audio(output_path: str, duration: int = 5, sample_rate: int = 16000):
    """Create sample audio for testing"""
    logger.info(f"Creating sample audio: {output_path}")
    
    # Generate audio signal
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Create a simple audio signal
    frequency = 440  # A4 note
    audio = np.sin(2 * np.pi * frequency * t)
    
    # Add some harmonics
    audio += 0.3 * np.sin(2 * np.pi * frequency * 2 * t)
    audio += 0.1 * np.sin(2 * np.pi * frequency * 3 * t)
    
    # Add some noise
    noise = 0.05 * np.random.randn(len(audio))
    audio += noise
    
    # Normalize
    audio = audio / np.max(np.abs(audio))
    
    # Convert to 16-bit PCM
    audio_16bit = (audio * 32767).astype(np.int16)
    
    # Save as WAV file
    import soundfile as sf
    sf.write(output_path, audio_16bit, sample_rate)
    
    logger.info(f"✅ Sample audio created: {output_path}")

def create_demo_dataset(output_dir: str = "demo_dataset"):
    """Create a demo dataset for testing"""
    logger.info(f"Creating demo dataset in: {output_dir}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Create multiple sample videos
    video_files = []
    
    for i in range(3):
        video_path = os.path.join(output_dir, f"sample_video_{i+1}.mp4")
        create_sample_video(video_path, duration=3, fps=30)
        video_files.append(video_path)
    
    # Create a README for the demo dataset
    readme_path = os.path.join(output_dir, "README.txt")
    with open(readme_path, 'w') as f:
        f.write("Demo Dataset for Deepfake Detection\n")
        f.write("==================================\n\n")
        f.write("This directory contains sample videos for testing the deepfake detection application.\n\n")
        f.write("Files:\n")
        for i, video_file in enumerate(video_files, 1):
            f.write(f"  {i}. {os.path.basename(video_file)}\n")
        f.write("\nUsage:\n")
        f.write("  python cli.py predict sample_video_1.mp4\n")
        f.write("  python cli.py batch demo_dataset/\n")
    
    logger.info(f"✅ Demo dataset created with {len(video_files)} videos")
    return video_files

def run_demo_analysis():
    """Run a demo analysis"""
    logger.info("Running demo analysis...")
    
    try:
        # Create demo dataset
        demo_files = create_demo_dataset()
        
        if not demo_files:
            logger.error("Failed to create demo dataset")
            return False
        
        # Test the application with the first video
        test_video = demo_files[0]
        logger.info(f"Testing with video: {test_video}")
        
        # Import and test our modules
        from utils import create_inference_engine
        
        # Create inference engine
        logger.info("Creating inference engine...")
        inference_engine = create_inference_engine()
        
        # Run prediction
        logger.info("Running prediction...")
        results = inference_engine.predict_video(
            video_path=test_video,
            generate_explanations=True,
            save_explanations=True,
            output_dir="demo_results"
        )
        
        # Display results
        logger.info("📊 Demo Analysis Results:")
        logger.info(f"   Video: {os.path.basename(test_video)}")
        logger.info(f"   Prediction: {results['class_name']}")
        logger.info(f"   Confidence: {results['confidence']:.2%}")
        logger.info(f"   Real Probability: {results['prediction_probabilities']['real']:.4f}")
        logger.info(f"   Deepfake Probability: {results['prediction_probabilities']['deepfake']:.4f}")
        
        logger.info("✅ Demo analysis completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Demo analysis failed: {e}")
        return False

def main():
    """Main demo function"""
    logger.info("🎭 Deepfake Detection Application Demo")
    logger.info("=" * 50)
    
    # Check if we're in the right directory
    if not os.path.exists("requirements.txt"):
        logger.error("❌ Please run this script from the project root directory")
        return False
    
    # Run demo
    success = run_demo_analysis()
    
    if success:
        logger.info("\n🎉 Demo completed successfully!")
        logger.info("\n📁 Generated files:")
        logger.info("   - demo_dataset/ (sample videos)")
        logger.info("   - demo_results/ (analysis results)")
        
        logger.info("\n🚀 Next steps:")
        logger.info("   1. Launch web app: python cli.py web")
        logger.info("   2. Analyze your own videos: python cli.py predict your_video.mp4")
        logger.info("   3. Batch process: python cli.py batch demo_dataset/")
        logger.info("   4. Check README.md for detailed instructions")
    else:
        logger.error("❌ Demo failed. Please check the error messages above.")
        logger.info("\n🔧 Troubleshooting:")
        logger.info("   1. Run test script: python test_installation.py")
        logger.info("   2. Check dependencies: pip install -r requirements.txt")
        logger.info("   3. Verify Python version compatibility")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
