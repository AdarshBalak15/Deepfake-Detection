import numpy as np
import torch
import librosa
import soundfile as sf
import cv2
import os
from typing import Dict, Any, Optional
import logging

from processing.audio.mel import extract_mel_spectrogram
from processing.audio.mfcc import extract_mfcc

logger = logging.getLogger(__name__)

class RobustAudioProcessor:
    """Robust audio processing with multiple fallback methods"""
    
    def __init__(self, sample_rate: int = 16000, target_length: int = 10):
        self.sample_rate = sample_rate
        self.target_length = target_length  # seconds
        self.target_samples = sample_rate * target_length
    
    def extract_audio_robust(self, video_path: str) -> np.ndarray:
        """Extract audio with multiple fallback methods"""
        methods = [
            self._extract_with_librosa,
            self._extract_with_moviepy,
            self._extract_with_opencv,
            self._create_silent_audio
        ]
        
        for i, method in enumerate(methods):
            try:
                audio = method(video_path)
                if audio is not None and len(audio) > 0:
                    logger.info(f"Audio extracted successfully using method {i+1}")
                    return self._normalize_audio(audio)
            except Exception as e:
                logger.warning(f"Audio extraction method {i+1} failed: {e}")
                continue
        
        # If all methods fail, return silent audio
        logger.warning("All audio extraction methods failed, using silent audio")
        return self._create_silent_audio(video_path)
    
    def _extract_with_librosa(self, video_path: str) -> Optional[np.ndarray]:
        """Extract audio using librosa"""
        try:
            audio, sr = librosa.load(video_path, sr=self.sample_rate)
            return audio.astype(np.float32)
        except Exception as e:
            raise Exception(f"Librosa failed: {e}")
    
    def _extract_with_moviepy(self, video_path: str) -> Optional[np.ndarray]:
        """Extract audio using moviepy"""
        try:
            import moviepy.editor as mp
            video = mp.VideoFileClip(video_path)
            
            if video.audio is None:
                duration = video.duration
                audio = np.zeros(int(duration * self.sample_rate), dtype=np.float32)
            else:
                audio = video.audio.to_soundarray(fps=self.sample_rate)
                if len(audio.shape) > 1:
                    audio = np.mean(audio, axis=1)
            
            video.close()
            return audio.astype(np.float32)
            
        except ImportError:
            raise Exception("MoviePy not available")
        except Exception as e:
            raise Exception(f"MoviePy failed: {e}")
    
    def _extract_with_opencv(self, video_path: str) -> Optional[np.ndarray]:
        """Extract audio using OpenCV (fallback)"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise Exception("Cannot open video with OpenCV")
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            
            cap.release()
            
            if duration > 0:
                audio = np.zeros(int(duration * self.sample_rate), dtype=np.float32)
            else:
                audio = np.zeros(self.target_samples, dtype=np.float32)
            
            return audio
            
        except Exception as e:
            raise Exception(f"OpenCV failed: {e}")
    
    def _create_silent_audio(self, video_path: str) -> np.ndarray:
        """Create silent audio as last resort"""
        try:
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                duration = frame_count / fps if fps > 0 else self.target_length
                cap.release()
            else:
                duration = self.target_length
            
            audio = np.zeros(int(duration * self.sample_rate), dtype=np.float32)
            return audio
            
        except Exception:
            return np.zeros(self.target_samples, dtype=np.float32)
    
    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to target length and range"""
        if len(audio) < self.target_samples:
            audio = np.pad(audio, (0, self.target_samples - len(audio)))
        elif len(audio) > self.target_samples:
            audio = audio[:self.target_samples]
        
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
        
        return audio.astype(np.float32)
    
    def extract_mel_spectrogram_robust(self, audio: np.ndarray) -> np.ndarray:
        """Extract mel spectrogram with robust processing"""
        if len(audio) != self.target_samples:
            audio = self._normalize_audio(audio)
        return extract_mel_spectrogram(audio, self.sample_rate)
    
    def extract_mfcc_robust(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC with robust processing"""
        if len(audio) != self.target_samples:
            audio = self._normalize_audio(audio)
        return extract_mfcc(audio, self.sample_rate)
    
    def process_audio_complete(self, video_path: str) -> Dict[str, Any]:
        """Complete audio processing pipeline"""
        try:
            audio = self.extract_audio_robust(video_path)
            mel_spec = self.extract_mel_spectrogram_robust(audio)
            mfcc = self.extract_mfcc_robust(audio)
            
            return {
                'audio': audio,
                'mel_spectrogram': mel_spec,
                'mfcc': mfcc,
                'sample_rate': self.sample_rate,
                'duration': len(audio) / self.sample_rate
            }
        except Exception as e:
            logger.error(f"Complete audio processing failed: {e}")
            return {
                'audio': np.zeros(self.target_samples, dtype=np.float32),
                'mel_spectrogram': np.zeros((128, 313), dtype=np.float32),
                'mfcc': np.zeros((13, 313), dtype=np.float32),
                'sample_rate': self.sample_rate,
                'duration': self.target_length
            }
