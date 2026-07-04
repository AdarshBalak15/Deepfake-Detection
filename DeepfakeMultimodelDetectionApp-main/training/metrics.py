import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from typing import Dict, Any

def calculate_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Calculates Equal Error Rate (EER)"""
    from scipy.optimize import brentq
    from scipy.interpolate import interp1d
    from sklearn.metrics import roc_curve
    
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    eer = brentq(lambda x : 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return float(eer)

def compute_classification_metrics(y_true: np.ndarray, y_probs: np.ndarray) -> Dict[str, Any]:
    """
    Computes classification metrics for predictions
    
    Args:
        y_true: Ground-truth binary labels (N,)
        y_probs: Predicted deepfake class probabilities (N,)
    """
    y_pred = (y_probs >= 0.5).astype(int)
    
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    
    try:
        auc = roc_auc_score(y_true, y_probs)
    except:
        auc = 0.5
        
    try:
        eer = calculate_eer(y_true, y_probs)
    except:
        eer = 0.5
        
    return {
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1_score': float(f1),
        'auc': float(auc),
        'eer': float(eer)
    }
