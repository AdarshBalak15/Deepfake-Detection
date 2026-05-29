import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional
import os

class VGGishEncoder(nn.Module):
    """VGGish-based audio encoder for deepfake detection"""
    
    def __init__(self, input_channels: int = 1, 
                 num_classes: int = 2,
                 dropout_rate: float = 0.3):
        super(VGGishEncoder, self).__init__()
        
        # Simplified VGGish-like architecture for processed features
        self.feature_dim = 256  # Match the output from AudioFeatureProcessor
        
        # Simple classifier for processed features
        self.classifier_input_dim = 256
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, self.feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim // 2, num_classes)
        )
        
        # Feature extraction head (for fusion)
        self.feature_head = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, self.feature_dim // 2),
            nn.ReLU(),
            nn.Linear(self.feature_dim // 2, 512)  # Fixed feature size for fusion
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through VGGish encoder
        
        Args:
            x: Input tensor of shape (batch_size, 256, 1, 1) from AudioFeatureProcessor
            
        Returns:
            features: Audio features for fusion (batch_size, 512)
            logits: Classification logits (batch_size, num_classes)
        """
        # Flatten the input (already processed by AudioFeatureProcessor)
        x = x.view(x.size(0), -1)  # (batch_size, 256)
        
        # Extract features for fusion
        fusion_features = self.feature_head(x)
        
        # Classification
        logits = self.classifier(x)
        
        return fusion_features, logits

class AudioFeatureProcessor(nn.Module):
    """Process audio features for VGGish model"""
    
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

class AudioDeepfakeDetector(nn.Module):
    """Complete audio deepfake detection model"""
    
    def __init__(self, mel_bins: int = 128,
                 num_classes: int = 2,
                 dropout_rate: float = 0.3):
        super(AudioDeepfakeDetector, self).__init__()
        
        self.audio_processor = AudioFeatureProcessor(mel_bins=mel_bins)
        self.vggish_encoder = VGGishEncoder(
            input_channels=1,
            num_classes=num_classes,
            dropout_rate=dropout_rate
        )
        
    def forward(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> dict:
        """
        Forward pass through audio detector
        
        Args:
            mel_spec: Mel spectrogram (batch_size, mel_bins, time_frames)
            mfcc: MFCC features (batch_size, n_mfcc, time_frames)
            
        Returns:
            Dictionary containing:
                - audio_features: Features for fusion
                - audio_logits: Classification logits
        """
        # Ensure proper tensor shapes
        if len(mel_spec.shape) == 2:
            mel_spec = mel_spec.unsqueeze(0)
        if len(mfcc.shape) == 2:
            mfcc = mfcc.unsqueeze(0)
        
        # Process audio features
        processed_features = self.audio_processor(mel_spec, mfcc)
        
        # Get audio features and classification
        audio_features, audio_logits = self.vggish_encoder(processed_features)
        
        return {
            'audio_features': audio_features,
            'audio_logits': audio_logits
        }
    
    def get_audio_features(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> torch.Tensor:
        """Get only audio features for fusion"""
        processed_features = self.audio_processor(mel_spec, mfcc)
        features, _ = self.vggish_encoder(processed_features)
        return features
    
    def predict(self, mel_spec: torch.Tensor, mfcc: torch.Tensor) -> torch.Tensor:
        """Get classification prediction"""
        processed_features = self.audio_processor(mel_spec, mfcc)
        _, logits = self.vggish_encoder(processed_features)
        return F.softmax(logits, dim=1)

class AudioArtifactDetector(nn.Module):
    """Specialized model for detecting audio artifacts"""
    
    def __init__(self, input_dim: int = 128):
        super(AudioArtifactDetector, self).__init__()
        
        self.artifact_detector = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Detect artifacts in audio features
        
        Args:
            x: Input tensor of shape (batch_size, features, time_frames)
            
        Returns:
            artifact_scores: Artifact probability (batch_size, 1)
        """
        return self.artifact_detector(x)

def create_audio_model(mel_bins: int = 128,
                      device: str = 'cuda' if torch.cuda.is_available() else 'cpu') -> AudioDeepfakeDetector:
    """Create and initialize audio deepfake detection model"""
    model = AudioDeepfakeDetector(mel_bins=mel_bins)
    model = model.to(device)
    return model

def load_pretrained_audio_model(model_path: str, 
                               device: str = 'cuda' if torch.cuda.is_available() else 'cpu') -> AudioDeepfakeDetector:
    """Load pretrained audio model"""
    model = create_audio_model(device=device)
    
    if model_path and os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded pretrained audio model from {model_path}")
    
    return model
