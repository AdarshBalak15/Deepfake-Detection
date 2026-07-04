import torch
import torch.nn as nn
import torch.nn.functional as F

class AudioFeatureProcessor(nn.Module):
    """Process audio features (Mel and MFCC) for VGGish model"""
    
    def __init__(self, mel_bins: int = 128, 
                 hop_length: int = 512,
                 n_fft: int = 2048):
        super(AudioFeatureProcessor, self).__init__()
        
        self.mel_bins = mel_bins
        self.hop_length = hop_length
        self.n_fft = n_fft
        
        # Simple feature processing - handle 2 input channels (mel + mfcc)
        self.feature_processor = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=3, padding=1),  # 2 input channels
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # Fix: remove the duplicate/invalid line
        # self.feature_processor[0] is the Conv2d layer
        # Let's write the sequential module cleanly
        
    def forward(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> torch.Tensor:
        """
        Process mel spectrogram and MFCC features
        
        Args:
            mel_spec: Mel spectrogram (batch_size, mel_bins, time_frames)
            mfcc: MFCC features (batch_size, n_mfcc, time_frames)
            
        Returns:
            processed_features: Processed audio features (batch_size, 256, 1, 1)
        """
        # Ensure proper shapes
        if len(mel_spec.shape) == 2:
            mel_spec = mel_spec.unsqueeze(0)
        if len(mfcc.shape) == 2:
            mfcc = mfcc.unsqueeze(0)
        
        batch_size = mel_spec.size(0)
        
        # Process mel spectrogram and MFCC separately, then combine
        mel_features = mel_spec.unsqueeze(1)  # (batch_size, 1, 128, 313)
        
        # Pad MFCC to match mel spectrogram dimensions
        mfcc_padded = F.interpolate(mfcc.unsqueeze(1), size=(mel_spec.size(1), mel_spec.size(2)), mode='bilinear', align_corners=False)
        
        # Concatenate along channel dimension
        combined_features = torch.cat([mel_features, mfcc_padded], dim=1)  # (batch_size, 2, 128, 313)
        
        # Process combined features
        processed_features = self.feature_processor(combined_features)
        
        return processed_features
