import numpy as np
import torch
from processing.video.video_processor import ImprovedVideoProcessor
from processing.audio.audio_processor import RobustAudioProcessor

class MultimodalPreprocessor:
    """Combines video and audio preprocessing tools for dataset pipeline"""
    def __init__(self, target_size=(224, 224), max_frames=300, sample_rate=16000):
        self.video_processor = ImprovedVideoProcessor(
            target_size=target_size, 
            max_frames=max_frames, 
            audio_sample_rate=sample_rate
        )
        self.audio_processor = RobustAudioProcessor(sample_rate=sample_rate)
        
    def preprocess_video(self, video_path: str) -> dict:
        """Process video and audio complete pipeline"""
        return self.video_processor.process_video(video_path)
