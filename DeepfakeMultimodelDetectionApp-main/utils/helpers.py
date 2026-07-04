import os
import json
import numpy as np
import torch
from typing import Any

def ensure_dir(path: str) -> None:
    """Ensure directory exists"""
    os.makedirs(path, exist_ok=True)

def clean_for_json(obj: Any) -> Any:
    """Recursively clean objects to make them JSON serializable"""
    if isinstance(obj, dict):
        return {str(k): clean_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [clean_for_json(x) for x in obj]
    elif isinstance(obj, np.ndarray):
        return clean_for_json(obj.tolist())
    elif isinstance(obj, torch.Tensor):
        return clean_for_json(obj.detach().cpu().numpy())
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, (float, int, str, bool)) or obj is None:
        return obj
    else:
        try:
            json.dumps(obj)
            return obj
        except TypeError:
            return str(obj)
