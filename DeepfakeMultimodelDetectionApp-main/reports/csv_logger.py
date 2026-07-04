import csv
import os
from datetime import datetime
from typing import Dict, Any

def log_prediction_to_csv(results: Dict[str, Any], filepath: str = "outputs/logs/predictions.csv") -> None:
    """Logs prediction results to a CSV file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    file_exists = os.path.exists(filepath)
    
    with open(filepath, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                'timestamp', 
                'video_path', 
                'predicted_class', 
                'class_name', 
                'confidence', 
                'real_prob', 
                'deepfake_prob'
            ])
        
        writer.writerow([
            results.get('timestamp', datetime.now().isoformat()),
            results.get('video_path', ''),
            results.get('predicted_class', -1),
            results.get('class_name', 'Unknown'),
            results.get('confidence', 0.0),
            results.get('prediction_probabilities', {}).get('real', 0.0),
            results.get('prediction_probabilities', {}).get('deepfake', 0.0)
        ])
