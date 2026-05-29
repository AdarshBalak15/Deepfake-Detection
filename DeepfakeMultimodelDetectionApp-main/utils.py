import torch
import torch.nn as nn
import numpy as np
import os
import json
import pickle
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime
import cv2
import librosa
from pathlib import Path
from improved_video_processor import ImprovedVideoProcessor
from robust_audio_processor import RobustAudioProcessor
from robust_frame_processor import RobustFrameProcessor
from comprehensive_explainability import create_comprehensive_explainability_tools
from fast_working_app import create_fast_explainability_tools
from final_working_app import create_working_explainability_tools
from targeted_explainability import create_targeted_explainability_tools

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelManager:
    """Manages model loading, saving, and inference"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.models = {}
        self.model_configs = {}
    
    def load_model(self, model_type: str, model_path: Optional[str] = None, 
                   config: Optional[Dict] = None) -> nn.Module:
        """
        Load a model based on type and path
        
        Args:
            model_type: Type of model ('visual', 'audio', 'multimodal')
            model_path: Path to model weights
            config: Model configuration
            
        Returns:
            Loaded model
        """
        if model_type == 'visual':
            from visual_model import create_visual_model, load_pretrained_visual_model
            
            if model_path and os.path.exists(model_path):
                model = load_pretrained_visual_model(model_path, self.device)
            else:
                model = create_visual_model(device=self.device)
                
        elif model_type == 'audio':
            from audio_model import create_audio_model, load_pretrained_audio_model
            
            if model_path and os.path.exists(model_path):
                model = load_pretrained_audio_model(model_path, self.device)
            else:
                model = create_audio_model(device=self.device)
                
        elif model_type == 'multimodal':
            from transformer_fusion import create_multimodal_model, load_multimodal_model
            
            if model_path and os.path.exists(model_path):
                # Load multimodal model
                visual_path = config.get('visual_model_path', '')
                audio_path = config.get('audio_model_path', '')
                fusion_path = config.get('fusion_model_path', '')
                
                model = load_multimodal_model(visual_path, audio_path, fusion_path, self.device)
            else:
                # Create new multimodal model
                visual_model = self.load_model('visual')
                audio_model = self.load_model('audio')
                model = create_multimodal_model(visual_model, audio_model, self.device)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.models[model_type] = model
        logger.info(f"Loaded {model_type} model on {self.device}")
        
        return model
    
    def save_model(self, model_type: str, save_path: str, 
                   additional_info: Optional[Dict] = None) -> None:
        """
        Save model weights and configuration
        
        Args:
            model_type: Type of model to save
            save_path: Path to save model
            additional_info: Additional information to save
        """
        if model_type not in self.models:
            raise ValueError(f"Model {model_type} not loaded")
        
        model = self.models[model_type]
        
        # Create save directory
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Prepare checkpoint
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'model_type': model_type,
            'timestamp': datetime.now().isoformat(),
            'device': self.device
        }
        
        if additional_info:
            checkpoint.update(additional_info)
        
        # Save checkpoint
        torch.save(checkpoint, save_path)
        logger.info(f"Saved {model_type} model to {save_path}")
    
    def get_model(self, model_type: str) -> nn.Module:
        """Get loaded model"""
        if model_type not in self.models:
            raise ValueError(f"Model {model_type} not loaded")
        return self.models[model_type]

class VideoProcessor:
    """Processes video files for deepfake detection"""
    
    def __init__(self, max_frames: int = 300, frame_size: Tuple[int, int] = (224, 224)):
        self.max_frames = max_frames
        self.frame_size = frame_size
    
    def process_video(self, video_path: str) -> Dict[str, Any]:
        """
        Process video file and extract features
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary containing processed data
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        logger.info(f"Processing video: {video_path}")
        
        # Extract frames
        frames = self._extract_frames(video_path)
        
        # Extract audio
        audio = self._extract_audio(video_path)
        
        # Extract audio features
        mel_spec = self._extract_mel_spectrogram(audio)
        mfcc = self._extract_mfcc(audio)
        
        return {
            'frames': frames,
            'audio': audio,
            'mel_spectrogram': mel_spec,
            'mfcc': mfcc,
            'video_path': video_path,
            'num_frames': len(frames),
            'audio_length': len(audio)
        }
    
    def _extract_frames(self, video_path: str) -> np.ndarray:
        """Extract frames from video"""
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while len(frames) < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize and convert color
            frame = cv2.resize(frame, self.frame_size)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        
        cap.release()
        
        # Pad or truncate
        if len(frames) < self.max_frames:
            last_frame = frames[-1] if frames else np.zeros((*self.frame_size, 3), dtype=np.uint8)
            frames.extend([last_frame] * (self.max_frames - len(frames)))
        else:
            frames = frames[:self.max_frames]
        
        return np.array(frames)
    
    def _extract_audio(self, video_path: str) -> np.ndarray:
        """Extract audio from video"""
        try:
            # Try librosa first
            audio, sr = librosa.load(video_path, sr=16000)
            return audio
        except Exception as e:
            logger.warning(f"Error extracting audio with librosa: {e}")
            
            try:
                # Try moviepy as fallback
                from moviepy.editor import VideoFileClip
                video = VideoFileClip(video_path)
                audio = video.audio
                
                if audio is None:
                    duration = video.duration
                    audio_array = np.zeros(int(duration * 16000))
                else:
                    audio_array = audio.to_soundarray(fps=16000)
                    if len(audio_array.shape) > 1:
                        audio_array = np.mean(audio_array, axis=1)
                
                video.close()
                audio.close()
                
                if np.max(np.abs(audio_array)) > 0:
                    audio_array = audio_array / np.max(np.abs(audio_array))
                
                return audio_array.astype(np.float32)
                
            except Exception as e2:
                logger.warning(f"Error extracting audio with moviepy: {e2}")
                # Return silent audio with proper length
                return np.zeros(16000 * 10, dtype=np.float32)  # 10 seconds of silence
    
    def _extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract mel spectrogram"""
        # Ensure audio length
        target_length = 16000 * 10  # 10 seconds
        if len(audio) > target_length:
            audio = audio[:target_length]
        elif len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=16000,
            n_mels=128,
            hop_length=512,
            n_fft=2048
        )
        
        return librosa.power_to_db(mel_spec, ref=np.max)
    
    def _extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC features"""
        target_length = 16000 * 10
        if len(audio) > target_length:
            audio = audio[:target_length]
        elif len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=16000,
            n_mfcc=13,
            hop_length=512
        )
        
        return mfcc

class InferenceEngine:
    """Handles inference for deepfake detection"""
    
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.video_processor = ImprovedVideoProcessor(
            target_size=(224, 224),
            max_frames=300,
            preserve_aspect_ratio=True
        )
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
        Predict deepfake for a video file
        
        Args:
            video_path: Path to video file
            generate_explanations: Whether to generate explanations
            save_explanations: Whether to save explanations
            output_dir: Directory to save outputs
            
        Returns:
            Prediction results
        """
        logger.info(f"Predicting deepfake for video: {video_path}")
        
        # Process video with robust components
        logger.info("Processing video frames...")
        frame_result = self.frame_processor.process_video_frames(video_path)
        frames_tensor = frame_result['frames_tensor']
        
        logger.info("Processing audio...")
        audio_result = self.audio_processor.process_audio_complete(video_path)
        mel_spec_tensor = torch.FloatTensor(audio_result['mel_spectrogram']).unsqueeze(0)
        mfcc_tensor = torch.FloatTensor(audio_result['mfcc']).unsqueeze(0)
        
        # Move to device
        frames_tensor = frames_tensor.to(self.model_manager.device)
        mel_spec_tensor = mel_spec_tensor.to(self.model_manager.device)
        mfcc_tensor = mfcc_tensor.to(self.model_manager.device)
        
        # Get multimodal model
        multimodal_model = self.model_manager.get_model('multimodal')
        
        # Predict
        with torch.no_grad():
            prediction = multimodal_model.predict(frames_tensor, mel_spec_tensor, mfcc_tensor)
            predicted_class = prediction.argmax(dim=1).item()
            confidence = prediction[0, predicted_class].item()
        
        # Prepare results
        results = {
            'video_path': video_path,
            'predicted_class': predicted_class,
            'class_name': 'Deepfake' if predicted_class == 1 else 'Real',
            'confidence': confidence,
            'prediction_probabilities': {
                'real': prediction[0, 0].item(),
                'deepfake': prediction[0, 1].item()
            },
            'timestamp': datetime.now().isoformat()
        }
        
        # Generate explanations if requested
        if generate_explanations:
            try:
                logger.info("Generating targeted explanations...")
                explainer = create_targeted_explainability_tools(multimodal_model)
                
                explanation_dir = output_dir if save_explanations else None
                explanations = explainer.explain_prediction_targeted(
                    video_path, save_dir=explanation_dir
                )
                
                results['explanations'] = explanations
                
                # Cleanup
                explainer.cleanup()
                
            except Exception as e:
                logger.warning(f"Failed to generate targeted explanations: {e}")
                # Fallback to working explanations
                try:
                    explainer = create_working_explainability_tools(multimodal_model)
                    explanations = explainer.explain_prediction(
                        video_path, save_dir=explanation_dir
                    )
                    results['explanations'] = explanations
                    explainer.cleanup()
                except Exception as e2:
                    logger.warning(f"All explanation methods failed: {e2}")
                    results['explanations'] = None
        
        # Save results if requested
        if save_explanations and output_dir:
            self._save_results(results, output_dir)
        
        return results
    
    def _save_results(self, results: Dict[str, Any], output_dir: str) -> None:
        """Save prediction results"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Clean results for JSON serialization
        clean_results = self._clean_results_for_json(results)
        
        # Save JSON results
        results_file = os.path.join(output_dir, 'prediction_results.json')
        with open(results_file, 'w') as f:
            json.dump(clean_results, f, indent=2)
        
        logger.info(f"Results saved to {output_dir}")
    
    def _clean_results_for_json(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Clean results to make them JSON serializable"""
        clean_results = {}
        
        for key, value in results.items():
            if key == 'explanations' and value is not None:
                # Clean explanations data
                clean_explanations = {}
                if 'visual' in value and value['visual'] is not None:
                    # Convert numpy arrays to lists
                    clean_visual = {}
                    if 'heatmaps' in value['visual']:
                        for frame_idx, heatmap in value['visual']['heatmaps'].items():
                            if isinstance(heatmap, np.ndarray):
                                clean_visual[str(frame_idx)] = heatmap.tolist()
                            else:
                                clean_visual[str(frame_idx)] = heatmap
                    clean_explanations['visual'] = clean_visual
                
                if 'audio' in value and value['audio'] is not None:
                    # Convert numpy arrays to lists
                    clean_audio = {}
                    for audio_key, audio_value in value['audio'].items():
                        if isinstance(audio_value, np.ndarray):
                            clean_audio[audio_key] = audio_value.tolist()
                        elif isinstance(audio_value, dict):
                            clean_audio[audio_key] = self._clean_dict_for_json(audio_value)
                        else:
                            clean_audio[audio_key] = audio_value
                    clean_explanations['audio'] = clean_audio
                
                if 'prediction' in value:
                    clean_explanations['prediction'] = value['prediction']
                
                clean_results[key] = clean_explanations
            elif isinstance(value, np.ndarray):
                clean_results[key] = value.tolist()
            elif isinstance(value, dict):
                clean_results[key] = self._clean_results_for_json(value)
            else:
                clean_results[key] = value
        
        return clean_results
    
    def _clean_dict_for_json(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean dictionary for JSON serialization"""
        clean_data = {}
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                clean_data[key] = value.tolist()
            elif isinstance(value, dict):
                clean_data[key] = self._clean_dict_for_json(value)
            else:
                clean_data[key] = value
        return clean_data

class ConfigManager:
    """Manages configuration files"""
    
    def __init__(self, config_path: str = 'config.json'):
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file"""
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
                with open(self.config_path, 'r') as f:
                    config = json.load(f)
                # Merge with defaults
                default_config.update(config)
            except Exception as e:
                logger.warning(f"Error loading config: {e}")
        
        return default_config
    
    def save_config(self) -> None:
        """Save configuration to file"""
        with open(self.config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value"""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value"""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value

def create_model_manager(config_path: str = 'config.json') -> ModelManager:
    """Create model manager with configuration"""
    config_manager = ConfigManager(config_path)
    device = config_manager.get('device', 'auto')
    
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    return ModelManager(device=device)

def create_inference_engine(config_path: str = 'config.json') -> InferenceEngine:
    """Create inference engine with configuration"""
    model_manager = create_model_manager(config_path)
    config_manager = ConfigManager(config_path)
    
    # Load models
    visual_path = config_manager.get('model_paths.visual_model')
    audio_path = config_manager.get('model_paths.audio_model')
    multimodal_path = config_manager.get('model_paths.multimodal_model')
    
    model_manager.load_model('visual', visual_path)
    model_manager.load_model('audio', audio_path)
    
    multimodal_config = {
        'visual_model_path': visual_path,
        'audio_model_path': audio_path,
        'fusion_model_path': multimodal_path
    }
    model_manager.load_model('multimodal', multimodal_path, multimodal_config)
    
    return InferenceEngine(model_manager)
