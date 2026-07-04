import numpy as np
import cv2

def random_horizontal_flip(frames: np.ndarray, p: float = 0.5) -> np.ndarray:
    """Randomly flips video frames horizontally"""
    if np.random.random() < p:
        return np.array([cv2.flip(frame, 1) for frame in frames])
    return frames

def add_audio_noise(audio: np.ndarray, noise_level: float = 0.005) -> np.ndarray:
    """Adds white Gaussian noise to audio signal"""
    noise = np.random.normal(0, 1, len(audio))
    return audio + noise_level * noise
