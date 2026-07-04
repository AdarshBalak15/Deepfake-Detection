import numpy as np
import librosa
import logging

logger = logging.getLogger(__name__)

def extract_mel_spectrogram(audio: np.ndarray, sample_rate: int = 16000, n_mels: int = 128, hop_length: int = 512, n_fft: int = 2048) -> np.ndarray:
    """Extract Mel Spectrogram from audio signal"""
    try:
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=sample_rate,
            n_mels=n_mels,
            hop_length=hop_length,
            n_fft=n_fft,
            fmin=0,
            fmax=sample_rate // 2
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db.astype(np.float32)
    except Exception as e:
        logger.warning(f"Mel spectrogram extraction failed: {e}")
        # Default shape calculation (313 frames for 10 seconds at 16kHz with hop_length=512)
        num_frames = 313
        return np.zeros((n_mels, num_frames), dtype=np.float32)
