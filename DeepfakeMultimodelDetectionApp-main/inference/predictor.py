import torch
from typing import Dict, Any

from processing.video.frame_processor import RobustFrameProcessor
from processing.audio.audio_processor import RobustAudioProcessor
from inference.model_loader import ModelManager
from inference.postprocessing import format_prediction_results

class Predictor:
    """Fast prediction interface without interpretability (GradCAM/LIME) overhead"""
    
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.audio_processor = RobustAudioProcessor()
        self.frame_processor = RobustFrameProcessor(
            target_size=(224, 224),
            max_frames=300,
            preserve_aspect_ratio=True,
            efficient_sampling=True
        )
        
    def predict(self, video_path: str) -> Dict[str, Any]:
        """Runs fast visual/audio extraction and multimodal detection"""
        # Extract features
        frame_result = self.frame_processor.process_video_frames(video_path)
        frames_tensor = frame_result['frames_tensor'].to(self.model_manager.device)
        
        audio_result = self.audio_processor.process_audio_complete(video_path)
        mel_spec_tensor = torch.FloatTensor(audio_result['mel_spectrogram']).unsqueeze(0).to(self.model_manager.device)
        mfcc_tensor = torch.FloatTensor(audio_result['mfcc']).unsqueeze(0).to(self.model_manager.device)
        
        # Multimodal prediction
        multimodal_model = self.model_manager.get_model('multimodal')
        with torch.no_grad():
            prediction = multimodal_model.predict(frames_tensor, mel_spec_tensor, mfcc_tensor)
            predicted_class = prediction.argmax(dim=1).item()
            confidence = prediction[0, predicted_class].item()
            
        return format_prediction_results(
            video_path=video_path,
            predicted_class=predicted_class,
            confidence=confidence,
            real_prob=prediction[0, 0].item(),
            deepfake_prob=prediction[0, 1].item()
        )
