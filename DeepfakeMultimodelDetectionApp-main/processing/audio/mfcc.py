import numpy as np
import librosa
import logging

logger = logging.getLogger(__name__)

def extract_mfcc(audio: np.ndarray, sample_rate: int = 16000, n_mfcc: int = 13, hop_length: int = 512, n_fft: int = 2048) -> np.ndarray:
    """Extract MFCC from audio signal"""
    try:
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sample_rate,
            n_mfcc=n_mfcc,
            hop_length=hop_length,
            n_fft=n_fft,
            fmin=0,
            fmax=sample_rate // 2
        )
        return mfcc.astype(np.float32)
    except Exception as e:
        logger.warning(f"MFCC extraction failed: {e}")
        num_frames = 313
        return np.zeros((n_mfcc, num_frames), dtype=np.float32)
