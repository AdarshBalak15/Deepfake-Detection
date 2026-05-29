import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Optional, Tuple
import numpy as np
import os

class EfficientNetV4VisualEncoder(nn.Module):
    """EfficientNetV4-based visual encoder for deepfake detection"""
    
    def __init__(self, model_name: str = 'efficientnetv2_rw_s', 
                 pretrained: bool = True, 
                 num_classes: int = 2,
                 dropout_rate: float = 0.3):
        super(EfficientNetV4VisualEncoder, self).__init__()
        
        # Load pretrained EfficientNetV4 model
        self.backbone = timm.create_model(
            model_name, 
            pretrained=pretrained, 
            num_classes=0,  # Remove classifier
            global_pool='avg'
        )
        
        # Get feature dimension
        self.feature_dim = self.backbone.num_features
        
        # Temporal modeling layers
        self.temporal_conv = nn.Conv1d(self.feature_dim, self.feature_dim, kernel_size=3, padding=1)
        self.temporal_norm = nn.BatchNorm1d(self.feature_dim)
        
        # Attention mechanism for temporal features
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=self.feature_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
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
        Forward pass through visual encoder
        
        Args:
            x: Input tensor of shape (batch_size, num_frames, channels, height, width)
            
        Returns:
            features: Visual features for fusion (batch_size, 512)
            logits: Classification logits (batch_size, num_classes)
        """
        batch_size, num_frames, channels, height, width = x.shape
        
        # Reshape for batch processing
        x = x.view(batch_size * num_frames, channels, height, width)
        
        # Extract features for each frame
        frame_features = self.backbone(x)  # (batch_size * num_frames, feature_dim)
        
        # Reshape back to temporal format
        frame_features = frame_features.view(batch_size, num_frames, self.feature_dim)
        
        # Temporal modeling
        # Transpose for conv1d: (batch_size, feature_dim, num_frames)
        temporal_features = frame_features.transpose(1, 2)
        temporal_features = self.temporal_conv(temporal_features)
        temporal_features = self.temporal_norm(temporal_features)
        temporal_features = F.relu(temporal_features)
        
        # Transpose back: (batch_size, num_frames, feature_dim)
        temporal_features = temporal_features.transpose(1, 2)
        
        # Apply temporal attention
        attended_features, _ = self.temporal_attention(
            temporal_features, temporal_features, temporal_features
        )
        
        # Global average pooling over temporal dimension
        global_features = torch.mean(attended_features, dim=1)  # (batch_size, feature_dim)
        
        # Extract features for fusion
        fusion_features = self.feature_head(global_features)
        
        # Classification
        logits = self.classifier(global_features)
        
        return fusion_features, logits

class VisualArtifactDetector(nn.Module):
    """Specialized model for detecting visual artifacts in frames"""
    
    def __init__(self, feature_dim: int = 512):
        super(VisualArtifactDetector, self).__init__()
        
        self.artifact_detector = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            
            nn.Flatten(),
            nn.Linear(256, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Detect artifacts in individual frames
        
        Args:
            x: Input tensor of shape (batch_size, num_frames, channels, height, width)
            
        Returns:
            artifact_scores: Artifact probability for each frame (batch_size, num_frames)
        """
        batch_size, num_frames, channels, height, width = x.shape
        
        # Process each frame
        x = x.view(batch_size * num_frames, channels, height, width)
        artifact_scores = self.artifact_detector(x)
        artifact_scores = artifact_scores.view(batch_size, num_frames)
        
        return artifact_scores

class VisualDeepfakeDetector(nn.Module):
    """Complete visual deepfake detection model"""
    
    def __init__(self, model_name: str = 'efficientnetv2_rw_s', 
                 pretrained: bool = True,
                 num_classes: int = 2):
        super(VisualDeepfakeDetector, self).__init__()
        
        self.visual_encoder = EfficientNetV4VisualEncoder(
            model_name=model_name,
            pretrained=pretrained,
            num_classes=num_classes
        )
        
        self.artifact_detector = VisualArtifactDetector()
        
    def forward(self, x: torch.Tensor) -> dict:
        """
        Forward pass through visual detector
        
        Args:
            x: Input tensor of shape (batch_size, num_frames, channels, height, width)
            
        Returns:
            Dictionary containing:
                - visual_features: Features for fusion
                - visual_logits: Classification logits
                - artifact_scores: Artifact detection scores per frame
        """
        # Get visual features and classification
        visual_features, visual_logits = self.visual_encoder(x)
        
        # Detect artifacts in frames
        artifact_scores = self.artifact_detector(x)
        
        return {
            'visual_features': visual_features,
            'visual_logits': visual_logits,
            'artifact_scores': artifact_scores
        }
    
    def get_visual_features(self, x: torch.Tensor) -> torch.Tensor:
        """Get only visual features for fusion"""
        features, _ = self.visual_encoder(x)
        return features
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get classification prediction"""
        _, logits = self.visual_encoder(x)
        return F.softmax(logits, dim=1)

def create_visual_model(model_name: str = 'efficientnetv2_rw_s', 
                       pretrained: bool = True,
                       device: str = 'cuda' if torch.cuda.is_available() else 'cpu') -> VisualDeepfakeDetector:
    """Create and initialize visual deepfake detection model"""
    model = VisualDeepfakeDetector(
        model_name=model_name,
        pretrained=pretrained
    )
    
    model = model.to(device)
    return model

def load_pretrained_visual_model(model_path: str, 
                                device: str = 'cuda' if torch.cuda.is_available() else 'cpu') -> VisualDeepfakeDetector:
    """Load pretrained visual model"""
    model = create_visual_model(device=device)
    
    if model_path and os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded pretrained visual model from {model_path}")
    
    return model
