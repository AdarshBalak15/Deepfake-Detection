import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import Dict, Any, Optional

def generate_prediction_chart(results: Dict[str, Any], save_path: Optional[str] = None) -> plt.Figure:
    """Generates a bar plot of deepfake prediction probabilities"""
    probs = results.get('prediction_probabilities', {})
    classes = list(probs.keys())
    values = [probs[c] for c in classes]
    
    # Capitalize label strings
    labels = [c.capitalize() for c in classes]
    
    fig, ax = plt.subplots(figsize=(6, 4))
    # Red/Green color mapping
    colors = ['#4CAF50' if label == 'Real' else '#F44336' for label in labels]
    
    sns.barplot(x=labels, y=values, ax=ax, palette=colors)
    ax.set_title('Deepfake Prediction Probability Comparison')
    ax.set_ylabel('Confidence Value')
    ax.set_ylim(0, 1.05)
    
    for i, v in enumerate(values):
        ax.text(i, v + 0.02, f"{v:.2%}", ha='center', fontweight='bold')
        
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    return fig
