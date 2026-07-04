import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
import os

def create_heatmap_overlay(frame: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    Overlays a heat map on top of an image frame.
    
    Args:
        frame: Original RGB frame (H, W, 3) normalized to [0, 255] or [0, 1]
        heatmap: 2D heatmap normalized to [0, 1]
        alpha: Opacity of the heatmap overlay
    """
    # Ensure frame is in [0, 255] uint8 format
    if frame.max() <= 1.0:
        frame = (frame * 255).astype(np.uint8)
    else:
        frame = frame.astype(np.uint8)
        
    # Resize heatmap to match frame size
    heatmap_resized = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]))
    
    # Scale heatmap to [0, 255]
    heatmap_norm = (heatmap_resized * 255).astype(np.uint8)
    
    # Apply colormap (cv2.COLORMAP_JET expects BGR, so we'll convert)
    heatmap_colored = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Combine
    overlay = cv2.addWeighted(frame, 1.0 - alpha, heatmap_colored, alpha, 0)
    return overlay

def save_visual_explanation(frame: np.ndarray, heatmap: np.ndarray, save_path: str, alpha: float = 0.4) -> None:
    """Save overlaid visual explanation to disk"""
    overlay = create_heatmap_overlay(frame, heatmap, alpha)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # Save as RGB using cv2 (requires BGR format for imwrite)
    cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

def plot_audio_importance(mel_importance: np.ndarray, mfcc_importance: np.ndarray, save_path: Optional[str] = None) -> plt.Figure:
    """Plot audio feature importance from LIME"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Mel importance
    sns.heatmap(mel_importance, ax=ax1, cmap='viridis', cbar_kws={'label': 'Importance'})
    ax1.set_title('Mel Spectrogram Frequency Band Importance')
    ax1.set_ylabel('Mel Bin')
    ax1.set_xlabel('Time Frame')
    
    # MFCC importance
    sns.heatmap(mfcc_importance, ax=ax2, cmap='magma', cbar_kws={'label': 'Importance'})
    ax2.set_title('MFCC Feature Importance')
    ax2.set_ylabel('MFCC Index')
    ax2.set_xlabel('Time Frame')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    return fig
