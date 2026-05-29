#!/usr/bin/env python3
"""
Command-line interface for Deepfake Multimodal Detection
"""

import argparse
import os
import sys
import json
import logging
from pathlib import Path
from typing import Optional

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils import create_inference_engine, ConfigManager
from explainability import create_explainability_tools

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def predict_video(video_path: str, 
                  config_path: str = 'config.json',
                  output_dir: Optional[str] = None,
                  generate_explanations: bool = True,
                  save_results: bool = True) -> dict:
    """
    Predict deepfake for a video file
    
    Args:
        video_path: Path to video file
        config_path: Path to configuration file
        output_dir: Output directory for results
        generate_explanations: Whether to generate explanations
        save_results: Whether to save results
        
    Returns:
        Prediction results
    """
    logger.info(f"Starting deepfake detection for: {video_path}")
    
    # Validate input - check for common video extensions
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv']
    video_file_found = False
    actual_video_path = video_path
    
    if os.path.exists(video_path):
        video_file_found = True
    else:
        # Try adding common extensions
        for ext in video_extensions:
            test_path = video_path + ext
            if os.path.exists(test_path):
                actual_video_path = test_path
                video_file_found = True
                break
    
    if not video_file_found:
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    if not os.path.exists(config_path):
        logger.warning(f"Config file not found: {config_path}. Using defaults.")
    
    # Create output directory
    if output_dir is None:
        output_dir = f"results_{os.path.basename(actual_video_path).split('.')[0]}"
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Create inference engine
        logger.info("Loading models...")
        inference_engine = create_inference_engine(config_path)
        
        # Run prediction
        logger.info("Running prediction...")
        results = inference_engine.predict_video(
            video_path=actual_video_path,
            generate_explanations=generate_explanations,
            save_explanations=save_results,
            output_dir=output_dir
        )
        
        # Print results
        print("\n" + "="*60)
        print("🎭 DEEPFAKE DETECTION RESULTS")
        print("="*60)
        print(f"Video: {os.path.basename(actual_video_path)}")
        print(f"Prediction: {results['class_name']}")
        print(f"Confidence: {results['confidence']:.2%}")
        print(f"Real Probability: {results['prediction_probabilities']['real']:.4f}")
        print(f"Deepfake Probability: {results['prediction_probabilities']['deepfake']:.4f}")
        print(f"Analysis Time: {results['timestamp']}")
        
        if generate_explanations and results.get('explanations'):
            print("\n🔍 Explanations generated successfully!")
            print(f"📁 Results saved to: {output_dir}")
        
        print("="*60)
        
        return results
        
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise

def batch_predict(input_dir: str,
                  config_path: str = 'config.json',
                  output_dir: Optional[str] = None,
                  generate_explanations: bool = True,
                  save_results: bool = True) -> list:
    """
    Batch predict multiple videos
    
    Args:
        input_dir: Directory containing video files
        config_path: Path to configuration file
        output_dir: Output directory for results
        generate_explanations: Whether to generate explanations
        save_results: Whether to save results
        
    Returns:
        List of prediction results
    """
    logger.info(f"Starting batch prediction for directory: {input_dir}")
    
    # Find video files
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(Path(input_dir).glob(f"*{ext}"))
        video_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
    
    if not video_files:
        raise ValueError(f"No video files found in {input_dir}")
    
    logger.info(f"Found {len(video_files)} video files")
    
    # Create output directory
    if output_dir is None:
        output_dir = f"batch_results_{len(video_files)}_videos"
    
    os.makedirs(output_dir, exist_ok=True)
    
    results = []
    
    for i, video_file in enumerate(video_files, 1):
        logger.info(f"Processing {i}/{len(video_files)}: {video_file.name}")
        
        try:
            # Create individual output directory
            individual_output = os.path.join(output_dir, video_file.stem)
            
            result = predict_video(
                video_path=str(video_file),
                config_path=config_path,
                output_dir=individual_output,
                generate_explanations=generate_explanations,
                save_results=save_results
            )
            
            results.append(result)
            
        except Exception as e:
            logger.error(f"Error processing {video_file.name}: {e}")
            continue
    
    # Save batch summary
    batch_summary = {
        'total_videos': len(video_files),
        'processed_videos': len(results),
        'failed_videos': len(video_files) - len(results),
        'results': results
    }
    
    summary_file = os.path.join(output_dir, 'batch_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(batch_summary, f, indent=2)
    
    logger.info(f"Batch processing complete. Summary saved to: {summary_file}")
    
    return results

def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(
        description="Deepfake Multimodal Detection CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze single video
  python cli.py predict video.mp4
  
  # Analyze with custom config
  python cli.py predict video.mp4 --config custom_config.json
  
  # Batch analyze directory
  python cli.py batch /path/to/videos --output-dir results
  
  # Analyze without explanations
  python cli.py predict video.mp4 --no-explanations
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Predict deepfake for single video')
    predict_parser.add_argument('video_path', help='Path to video file')
    predict_parser.add_argument('--config', default='config.json', help='Configuration file path')
    predict_parser.add_argument('--output-dir', help='Output directory for results')
    predict_parser.add_argument('--no-explanations', action='store_true', help='Skip explanation generation')
    predict_parser.add_argument('--no-save', action='store_true', help='Skip saving results')
    
    # Batch command
    batch_parser = subparsers.add_parser('batch', help='Batch predict multiple videos')
    batch_parser.add_argument('input_dir', help='Directory containing video files')
    batch_parser.add_argument('--config', default='config.json', help='Configuration file path')
    batch_parser.add_argument('--output-dir', help='Output directory for results')
    batch_parser.add_argument('--no-explanations', action='store_true', help='Skip explanation generation')
    batch_parser.add_argument('--no-save', action='store_true', help='Skip saving results')
    
    # Web app command
    web_parser = subparsers.add_parser('web', help='Launch web application')
    web_parser.add_argument('--port', type=int, default=8501, help='Port for web app')
    web_parser.add_argument('--host', default='localhost', help='Host for web app')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        if args.command == 'predict':
            predict_video(
                video_path=args.video_path,
                config_path=args.config,
                output_dir=args.output_dir,
                generate_explanations=not args.no_explanations,
                save_results=not args.no_save
            )
            
        elif args.command == 'batch':
            batch_predict(
                input_dir=args.input_dir,
                config_path=args.config,
                output_dir=args.output_dir,
                generate_explanations=not args.no_explanations,
                save_results=not args.no_save
            )
            
        elif args.command == 'web':
            import subprocess
            import sys
            
            logger.info(f"Launching web application on {args.host}:{args.port}")
            subprocess.run([
                sys.executable, '-m', 'streamlit', 'run', 'main_app.py',
                '--server.port', str(args.port),
                '--server.address', args.host
            ])
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Error: {e}")
        import sys
        sys.exit(1)

if __name__ == "__main__":
    main()
