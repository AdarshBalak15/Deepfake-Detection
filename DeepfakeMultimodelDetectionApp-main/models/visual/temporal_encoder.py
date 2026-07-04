import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalEncoder(nn.Module):
    """Temporal modeling module with Conv1D and Multihead Attention"""
    
    def __init__(self, feature_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super(TemporalEncoder, self).__init__()
        self.feature_dim = feature_dim
        
        self.temporal_conv = nn.Conv1d(feature_dim, feature_dim, kernel_size=3, padding=1)
        self.temporal_norm = nn.BatchNorm1d(feature_dim)
        
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for temporal modeling
        
        Args:
            frame_features: Tensor of shape (batch_size, num_frames, feature_dim)
            
        Returns:
            global_features: Average pooled attended features (batch_size, feature_dim)
        """
        batch_size, num_frames, feature_dim = frame_features.shape
        
        # Transpose for Conv1D: (batch_size, feature_dim, num_frames)
        x = frame_features.transpose(1, 2)
        x = self.temporal_conv(x)
        x = self.temporal_norm(x)
        x = F.relu(x)
        
        # Transpose back: (batch_size, num_frames, feature_dim)
        x = x.transpose(1, 2)
        
        # Apply temporal attention
        attended_features, _ = self.temporal_attention(x, x, x)
        
        # Global average pooling over temporal (frames) dimension
        global_features = torch.mean(attended_features, dim=1)  # (batch_size, feature_dim)
        
        return global_features
