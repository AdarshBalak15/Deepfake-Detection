import torch
from typing import Dict, Optional, Tuple, Any
import os
import logging
import json
from datetime import datetime

from processing.video.frame_processor import RobustFrameProcessor
from processing.audio.audio_processor import RobustAudioProcessor
from inference.model_loader import ModelManager
from inference.postprocessing import format_prediction_results

logger = logging.getLogger(__name__)

class InferenceEngine:
    """Coordinates deepfake detection inference (feature processing + prediction + explanation)"""
    
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.audio_processor = RobustAudioProcessor()
        self.frame_processor = RobustFrameProcessor(
            target_size=(224, 224),
            max_frames=300,
            preserve_aspect_ratio=True,
            efficient_sampling=True
        )
    
    def predict_video(self, video_path: str, 
                      generate_explanations: bool = True,
                      save_explanations: bool = False,
                      output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Predict deepfake status for a video file
        
        Args:
            video_path: Path to video file
            generate_explanations: Whether to generate explainability outputs
            save_explanations: Whether to save explanations to disk
            output_dir: Directory to save results and visualizations
            
        Returns:
            Formatted prediction results dictionary
        """
        logger.info(f"Predicting deepfake for video: {video_path}")
        
        # 1. Process video frames
        logger.info("Processing video frames...")
        frame_result = self.frame_processor.process_video_frames(video_path)
        frames_tensor = frame_result['frames_tensor']
        
        # 2. Process audio signals
        logger.info("Processing audio...")
        audio_result = self.audio_processor.process_audio_complete(video_path)
        mel_spec_tensor = torch.FloatTensor(audio_result['mel_spectrogram']).unsqueeze(0)
        mfcc_tensor = torch.FloatTensor(audio_result['mfcc']).unsqueeze(0)
        
        # Move to GPU/CPU device
        frames_tensor = frames_tensor.to(self.model_manager.device)
        mel_spec_tensor = mel_spec_tensor.to(self.model_manager.device)
        mfcc_tensor = mfcc_tensor.to(self.model_manager.device)
        
        # 3. Model Scoring
        multimodal_model = self.model_manager.get_model('multimodal')
        
        with torch.no_grad():
            prediction = multimodal_model.predict(frames_tensor, mel_spec_tensor, mfcc_tensor)
            predicted_class = prediction.argmax(dim=1).item()
            confidence = prediction[0, predicted_class].item()
            
        # 4. Prepare base results
        results = format_prediction_results(
            video_path=video_path,
            predicted_class=predicted_class,
            confidence=confidence,
            real_prob=prediction[0, 0].item(),
            deepfake_prob=prediction[0, 1].item()
        )
        
        # 5. Generate explanations if requested
        if generate_explanations:
            try:
                logger.info("Generating targeted explanations...")
                from explainability.targeted import create_targeted_explainability_tools
                explainer = create_targeted_explainability_tools(multimodal_model)
                
                explanation_dir = output_dir if save_explanations else None
                explanations = explainer.explain_prediction_targeted(
                    video_path, save_dir=explanation_dir
                )
                results['explanations'] = explanations
                explainer.cleanup()
                
            except Exception as e:
                logger.warning(f"Failed to generate targeted explanations: {e}")
                results['explanations'] = None
        
        # 6. Save results to output dir
        if save_explanations and output_dir:
            self._save_results(results, output_dir)
            
        return results
    
    def _save_results(self, results: Dict[str, Any], output_dir: str) -> None:
        """Save prediction JSON results"""
        from utils.helpers import clean_for_json
        cleaned_results = clean_for_json(results)
        os.makedirs(output_dir, exist_ok=True)
        results_file = os.path.join(output_dir, 'prediction_results.json')
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(cleaned_results, f, indent=2)
        logger.info(f"Results saved to {results_file}")


class ConfigManager:
    """Manages system configuration file configs/config.json"""
    
    def __init__(self, config_path: str = 'configs/config.json'):
        # Fallback to config.json in root if configs/config.json doesn't exist yet
        if not os.path.exists(config_path) and os.path.exists('config.json'):
            config_path = 'config.json'
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        default_config = {
            'model_paths': {
                'visual_model': '',
                'audio_model': '',
                'multimodal_model': ''
            },
            'processing': {
                'max_frames': 300,
                'frame_size': [224, 224],
                'audio_sample_rate': 16000
            },
            'inference': {
                'batch_size': 1,
                'generate_explanations': True,
                'save_explanations': False
            },
            'device': 'auto'
        }
        
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                default_config.update(config)
            except Exception as e:
                logger.warning(f"Error loading config: {e}")
                
        return default_config
    
    def save_config(self) -> None:
        """Save config parameters to file"""
        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2)
            
    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value
    
    def set(self, key: str, value: Any) -> None:
        keys = key.split('.')
        config = self.config
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        config[keys[-1]] = value

def create_model_manager(config_path: str = 'configs/config.json') -> ModelManager:
    """Create model manager with configuration"""
    config_manager = ConfigManager(config_path)
    device = config_manager.get('device', 'auto')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return ModelManager(device=device)

def create_inference_engine(config_path: str = 'configs/config.json') -> InferenceEngine:
    """Create inference engine with loaded checkpoints"""
    model_manager = create_model_manager(config_path)
    config_manager = ConfigManager(config_path)
    
    visual_path = config_manager.get('model_paths.visual_model')
    audio_path = config_manager.get('model_paths.audio_model')
    multimodal_path = config_manager.get('model_paths.multimodal_model')
    
    # Load individual models
    model_manager.load_model('visual', visual_path)
    model_manager.load_model('audio', audio_path)
    
    multimodal_config = {
        'visual_model_path': visual_path,
        'audio_model_path': audio_path,
        'fusion_model_path': multimodal_path
    }
    model_manager.load_model('multimodal', multimodal_path, multimodal_config)
    
    return InferenceEngine(model_manager)
