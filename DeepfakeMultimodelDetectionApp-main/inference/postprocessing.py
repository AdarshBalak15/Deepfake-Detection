import numpy as np
import torch
from datetime import datetime
from typing import Dict, Any

from utils.constants import CLASS_MAP
from utils.helpers import clean_for_json

def format_prediction_results(
    video_path: str, 
    predicted_class: int, 
    confidence: float, 
    real_prob: float, 
    deepfake_prob: float
) -> Dict[str, Any]:
    """Formats prediction probabilities and metadata into standard format"""
    results = {
        'video_path': video_path,
        'predicted_class': int(predicted_class),
        'class_name': CLASS_MAP.get(predicted_class, 'Unknown'),
        'confidence': float(confidence),
        'prediction_probabilities': {
            'real': float(real_prob),
            'deepfake': float(deepfake_prob)
        },
        'timestamp': datetime.now().isoformat()
    }
    return clean_for_json(results)
