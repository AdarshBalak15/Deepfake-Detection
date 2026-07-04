import numpy as np
import cv2

def crop_center(img: np.ndarray, cropx: int, cropy: int) -> np.ndarray:
    """Crop the center of an image"""
    y, x = img.shape[:2]
    startx = x // 2 - (cropx // 2)
    starty = y // 2 - (cropy // 2)    
    return img[starty:starty+cropy, startx:startx+cropx]

def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Normalize a signal to [-1, 1] range"""
    if np.max(np.abs(signal)) > 0:
        return signal / np.max(np.abs(signal))
    return signal
