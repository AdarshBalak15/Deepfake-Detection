import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from processing.video.video_processor import ImprovedVideoProcessor
from processing.audio.audio_processor import RobustAudioProcessor

class DeepfakeDataset(Dataset):
    """Dataset class for multimodal deepfake detection"""
    
    def __init__(self, video_paths: List[str], labels: List[int], 
                 video_processor: Optional[ImprovedVideoProcessor] = None, 
                 audio_processor: Optional[RobustAudioProcessor] = None):
        self.video_paths = video_paths
        self.labels = labels
        self.video_processor = video_processor or ImprovedVideoProcessor()
        self.audio_processor = audio_processor or RobustAudioProcessor()
    
    def __len__(self):
        return len(self.video_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        
        try:
            # Process video using modular video processor
            video_data = self.video_processor.process_video(video_path)
            frames = video_data['frames']
            mel_spec = video_data['mel_spectrogram']
            mfcc = video_data['mfcc']
            
            # Convert to tensors (batch shape formatting)
            # frames: (num_frames, channels, height, width)
            frames_tensor = torch.FloatTensor(frames).permute(0, 3, 1, 2) / 255.0
            mel_spec_tensor = torch.FloatTensor(mel_spec)
            mfcc_tensor = torch.FloatTensor(mfcc)
            
            return {
                'frames': frames_tensor,
                'mel_spectrogram': mel_spec_tensor,
                'mfcc': mfcc_tensor,
                'label': torch.tensor(label, dtype=torch.long)
            }
            
        except Exception as e:
            # Return fallback dummy data on failure
            frames_tensor = torch.zeros(300, 3, 224, 224)
            mel_spec_tensor = torch.zeros(128, 313)
            mfcc_tensor = torch.zeros(13, 313)
            
            return {
                'frames': frames_tensor,
                'mel_spectrogram': mel_spec_tensor,
                'mfcc': mfcc_tensor,
                'label': torch.tensor(label, dtype=torch.long)
            }

def create_data_loader(video_paths: List[str], labels: List[int], 
                       batch_size: int = 1, shuffle: bool = False) -> DataLoader:
    """Create data loader for deepfake detection training and evaluation"""
    video_processor = ImprovedVideoProcessor()
    audio_processor = RobustAudioProcessor()
    dataset = DeepfakeDataset(video_paths, labels, video_processor, audio_processor)
    
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
