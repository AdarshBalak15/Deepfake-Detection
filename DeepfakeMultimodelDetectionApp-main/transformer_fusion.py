import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict
import math

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(0), :]

class CrossModalAttention(nn.Module):
    """Cross-modal attention mechanism"""
    
    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super(CrossModalAttention, self).__init__()
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"
        
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Cross-modal attention forward pass
        
        Args:
            query: Query tensor (batch_size, seq_len, d_model)
            key: Key tensor (batch_size, seq_len, d_model)
            value: Value tensor (batch_size, seq_len, d_model)
            mask: Optional attention mask
            
        Returns:
            attended_features: Attended features (batch_size, seq_len, d_model)
        """
        batch_size = query.size(0)
        
        # Linear projections
        Q = self.q_linear(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_linear(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_linear(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        attended = torch.matmul(attention_weights, V)
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        
        return self.out(attended)

class MultimodalTransformerFusion(nn.Module):
    """Transformer-based fusion for multimodal features"""
    
    def __init__(self, visual_dim: int = 512, 
                 audio_dim: int = 512,
                 d_model: int = 512,
                 num_heads: int = 8,
                 num_layers: int = 6,
                 dropout: float = 0.1):
        super(MultimodalTransformerFusion, self).__init__()
        
        self.d_model = d_model
        
        # Feature projection layers
        self.visual_projection = nn.Linear(visual_dim, d_model)
        self.audio_projection = nn.Linear(audio_dim, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model)
        
        # Cross-modal attention layers
        self.cross_attention_layers = nn.ModuleList([
            CrossModalAttention(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Self-attention layers
        self.self_attention_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        
        # Layer normalization - need more layers for the complex architecture
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(num_layers * 4)  # Increased for all operations
        ])
        
        # Feed-forward networks
        self.feed_forward = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model)
            ) for _ in range(num_layers)
        ])
        
        # Final fusion layers
        self.fusion_layers = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 2)  # Binary classification
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, visual_features: torch.Tensor, 
                audio_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through multimodal transformer fusion
        
        Args:
            visual_features: Visual features (batch_size, visual_dim)
            audio_features: Audio features (batch_size, audio_dim)
            
        Returns:
            Dictionary containing:
                - fused_features: Fused multimodal features
                - fusion_logits: Final classification logits
                - attention_weights: Attention weights for explainability
        """
        batch_size = visual_features.size(0)
        
        # Project features to common dimension
        visual_proj = self.visual_projection(visual_features).unsqueeze(1)  # (batch_size, 1, d_model)
        audio_proj = self.audio_projection(audio_features).unsqueeze(1)    # (batch_size, 1, d_model)
        
        # Add positional encoding
        visual_proj = self.pos_encoding(visual_proj.transpose(0, 1)).transpose(0, 1)
        audio_proj = self.pos_encoding(audio_proj.transpose(0, 1)).transpose(0, 1)
        
        # Combine features for self-attention
        combined_features = torch.cat([visual_proj, audio_proj], dim=1)  # (batch_size, 2, d_model)
        
        attention_weights = []
        
        # Apply transformer layers
        for i in range(len(self.cross_attention_layers)):
            # Cross-modal attention
            visual_attended = self.cross_attention_layers[i](
                visual_proj, audio_proj, audio_proj
            )
            audio_attended = self.cross_attention_layers[i](
                audio_proj, visual_proj, visual_proj
            )
            
            # Residual connections and layer norm
            visual_proj = self.layer_norms[i * 2](visual_proj + visual_attended)
            audio_proj = self.layer_norms[i * 2 + 1](audio_proj + audio_attended)
            
            # Self-attention
            attended_features, attn_weights = self.self_attention_layers[i](
                combined_features, combined_features, combined_features
            )
            attention_weights.append(attn_weights)
            
            # Residual connection and layer norm
            combined_features = self.layer_norms[i * 2 + 2](combined_features + attended_features)
            
            # Feed-forward network
            ff_output = self.feed_forward[i](combined_features)
            combined_features = self.layer_norms[i * 2 + 3](combined_features + ff_output)
        
        # Global average pooling
        fused_features = torch.mean(combined_features, dim=1)  # (batch_size, d_model)
        
        # Separate visual and audio features for fusion
        visual_final = torch.mean(visual_proj, dim=1)
        audio_final = torch.mean(audio_proj, dim=1)
        
        # Concatenate for final classification
        concatenated_features = torch.cat([visual_final, audio_final], dim=1)
        fusion_logits = self.fusion_layers(concatenated_features)
        
        return {
            'fused_features': fused_features,
            'fusion_logits': fusion_logits,
            'attention_weights': attention_weights,
            'visual_features': visual_final,
            'audio_features': audio_final
        }

class MultimodalDeepfakeDetector(nn.Module):
    """Complete multimodal deepfake detection model"""
    
    def __init__(self, visual_model, audio_model, fusion_model):
        super(MultimodalDeepfakeDetector, self).__init__()
        
        self.visual_model = visual_model
        self.audio_model = audio_model
        self.fusion_model = fusion_model
        
        # Freeze individual models if needed
        self.freeze_individual_models = False
    
    def forward(self, frames: torch.Tensor, 
                mel_spec: torch.Tensor, 
                mfcc: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through complete multimodal detector
        
        Args:
            frames: Video frames (batch_size, num_frames, channels, height, width)
            mel_spec: Mel spectrogram (batch_size, mel_bins, time_frames)
            mfcc: MFCC features (batch_size, n_mfcc, time_frames)
            
        Returns:
            Dictionary containing all model outputs
        """
        # Get visual features and predictions
        visual_outputs = self.visual_model(frames)
        visual_features = visual_outputs['visual_features']
        visual_logits = visual_outputs['visual_logits']
        artifact_scores = visual_outputs['artifact_scores']
        
        # Get audio features and predictions
        audio_outputs = self.audio_model(mel_spec, mfcc)
        audio_features = audio_outputs['audio_features']
        audio_logits = audio_outputs['audio_logits']
        
        # Fuse multimodal features
        fusion_outputs = self.fusion_model(visual_features, audio_features)
        
        # Combine all outputs
        return {
            'visual_features': visual_features,
            'visual_logits': visual_logits,
            'visual_artifact_scores': artifact_scores,
            'audio_features': audio_features,
            'audio_logits': audio_logits,
            'fused_features': fusion_outputs['fused_features'],
            'fusion_logits': fusion_outputs['fusion_logits'],
            'attention_weights': fusion_outputs['attention_weights'],
            'final_features': fusion_outputs['visual_features'],
            'final_audio_features': fusion_outputs['audio_features']
        }
    
    def predict(self, frames: torch.Tensor, 
                mel_spec: torch.Tensor, 
                mfcc: torch.Tensor) -> torch.Tensor:
        """Get final prediction"""
        outputs = self.forward(frames, mel_spec, mfcc)
        return F.softmax(outputs['fusion_logits'], dim=1)
    
    def get_individual_predictions(self, frames: torch.Tensor, 
                                  mel_spec: torch.Tensor, 
                                  mfcc: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Get individual model predictions"""
        visual_outputs = self.visual_model(frames)
        audio_outputs = self.audio_model(mel_spec, mfcc)
        
        return {
            'visual_prediction': F.softmax(visual_outputs['visual_logits'], dim=1),
            'audio_prediction': F.softmax(audio_outputs['audio_logits'], dim=1),
            'visual_artifact_scores': visual_outputs['artifact_scores']
        }

def create_multimodal_model(visual_model, audio_model, 
                           device: str = 'cuda' if torch.cuda.is_available() else 'cpu') -> MultimodalDeepfakeDetector:
    """Create complete multimodal deepfake detection model"""
    
    # Create fusion model
    fusion_model = MultimodalTransformerFusion(
        visual_dim=512,
        audio_dim=512,
        d_model=512,
        num_heads=8,
        num_layers=6,
        dropout=0.1
    )
    
    # Create complete model
    multimodal_model = MultimodalDeepfakeDetector(
        visual_model=visual_model,
        audio_model=audio_model,
        fusion_model=fusion_model
    )
    
    multimodal_model = multimodal_model.to(device)
    return multimodal_model

def load_multimodal_model(visual_model_path: str, 
                         audio_model_path: str,
                         fusion_model_path: Optional[str] = None,
                         device: str = 'cuda' if torch.cuda.is_available() else 'cpu') -> MultimodalDeepfakeDetector:
    """Load complete multimodal model"""
    
    # Load individual models
    from visual_model import load_pretrained_visual_model
    from audio_model import load_pretrained_audio_model
    
    visual_model = load_pretrained_visual_model(visual_model_path, device)
    audio_model = load_pretrained_audio_model(audio_model_path, device)
    
    # Create multimodal model
    multimodal_model = create_multimodal_model(visual_model, audio_model, device)
    
    # Load fusion weights if available
    if fusion_model_path and os.path.exists(fusion_model_path):
        checkpoint = torch.load(fusion_model_path, map_location=device)
        multimodal_model.fusion_model.load_state_dict(checkpoint['fusion_state_dict'])
        print(f"Loaded fusion model from {fusion_model_path}")
    
    return multimodal_model
