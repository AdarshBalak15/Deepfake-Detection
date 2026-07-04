import torch
import torch.nn as nn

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
