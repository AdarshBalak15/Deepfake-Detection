import cv2
import numpy as np
import os
import librosa
from typing import Tuple, Dict, Any, Optional
import logging

from processing.audio.mel import extract_mel_spectrogram
from processing.audio.mfcc import extract_mfcc

logger = logging.getLogger(__name__)

class ImprovedVideoProcessor:
    """Enhanced video processor that handles various input resolutions"""
    
    def __init__(self, 
                 target_size: Tuple[int, int] = (224, 224),
                 max_frames: int = 300,
                 audio_sample_rate: int = 16000,
                 preserve_aspect_ratio: bool = True):
        """
        Initialize video processor
        
        Args:
            target_size: Target frame size (width, height)
            max_frames: Maximum number of frames to extract
            audio_sample_rate: Audio sample rate
            preserve_aspect_ratio: Whether to preserve aspect ratio when resizing
        """
        self.target_size = target_size
        self.max_frames = max_frames
        self.audio_sample_rate = audio_sample_rate
        self.preserve_aspect_ratio = preserve_aspect_ratio
        
    def process_video(self, video_path: str) -> Dict[str, Any]:
        """
        Process video file and extract features with intelligent resizing
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary containing processed data
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        logger.info(f"Processing video: {video_path}")
        
        # Get video properties first
        video_props = self._get_video_properties(video_path)
        logger.info(f"Original video: {video_props['width']}x{video_props['height']}, "
                    f"{video_props['fps']:.2f} FPS, {video_props['duration']:.2f}s")
        
        # Extract frames with intelligent resizing
        frames = self._extract_frames_intelligent(video_path, video_props)
        
        # Extract audio
        audio = self._extract_audio(video_path)
        
        # Extract audio features
        mel_spec = self._extract_mel_spectrogram(audio)
        mfcc = self._extract_mfcc(audio)
        
        return {
            'frames': frames,
            'audio': audio,
            'mel_spectrogram': mel_spec,
            'mfcc': mfcc,
            'video_path': video_path,
            'num_frames': len(frames),
            'audio_length': len(audio),
            'original_resolution': (video_props['width'], video_props['height']),
            'target_resolution': self.target_size,
            'fps': video_props['fps'],
            'duration': video_props['duration']
        }
    
    def _get_video_properties(self, video_path: str) -> Dict[str, Any]:
        """Get video properties"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        
        cap.release()
        
        return {
            'width': width,
            'height': height,
            'fps': fps,
            'frame_count': frame_count,
            'duration': duration
        }
    
    def _extract_frames_intelligent(self, video_path: str, video_props: Dict[str, Any]) -> np.ndarray:
        """Extract frames with intelligent resizing"""
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        total_frames = video_props['frame_count']
        if total_frames <= self.max_frames:
            frame_indices = list(range(total_frames))
        else:
            frame_indices = np.linspace(0, total_frames - 1, self.max_frames, dtype=int)
        
        logger.info(f"Sampling {len(frame_indices)} frames from {total_frames} total frames")
        
        original_size = (video_props['width'], video_props['height'])
        resize_params = self._calculate_resize_params(original_size)
        
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if not ret:
                logger.warning(f"Failed to read frame {frame_idx}")
                continue
            
            frame = self._resize_frame_intelligent(frame, resize_params)
            frames.append(frame)
        
        cap.release()
        
        if len(frames) < self.max_frames:
            if frames:
                last_frame = frames[-1]
                frames.extend([last_frame] * (self.max_frames - len(frames)))
            else:
                dummy_frame = np.zeros((*self.target_size[::-1], 3), dtype=np.uint8)
                frames = [dummy_frame] * self.max_frames
        
        return np.array(frames[:self.max_frames])
    
    def _calculate_resize_params(self, original_size: Tuple[int, int]) -> Dict[str, Any]:
        """Calculate optimal resize parameters"""
        orig_width, orig_height = original_size
        target_width, target_height = self.target_size
        
        if not self.preserve_aspect_ratio:
            return {
                'method': 'direct',
                'scale_x': target_width / orig_width,
                'scale_y': target_height / orig_height
            }
        
        scale_x = target_width / orig_width
        scale_y = target_height / orig_height
        scale = min(scale_x, scale_y)
        
        new_width = int(orig_width * scale)
        new_height = int(orig_height * scale)
        
        return {
            'method': 'aspect_ratio',
            'scale': scale,
            'new_size': (new_width, new_height),
            'pad_x': (target_width - new_width) // 2,
            'pad_y': (target_height - new_height) // 2
        }
    
    def _resize_frame_intelligent(self, frame: np.ndarray, resize_params: Dict[str, Any]) -> np.ndarray:
        """Resize frame using calculated parameters"""
        if resize_params['method'] == 'direct':
            resized = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)
        else:
            new_size = resize_params['new_size']
            resized = cv2.resize(frame, new_size, interpolation=cv2.INTER_LINEAR)
            
            pad_x = resize_params['pad_x']
            pad_y = resize_params['pad_y']
            
            padded = np.zeros((self.target_size[1], self.target_size[0], 3), dtype=np.uint8)
            padded[pad_y:pad_y+new_size[1], pad_x:pad_x+new_size[0]] = resized
            resized = padded
        
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return resized
    
    def _extract_audio(self, video_path: str) -> np.ndarray:
        """Extract audio from video"""
        try:
            audio, sr = librosa.load(video_path, sr=self.audio_sample_rate)
            return audio.astype(np.float32)
        except Exception as e:
            logger.warning(f"Error extracting audio with librosa: {e}")
            
            try:
                import moviepy.editor as mp
                video = mp.VideoFileClip(video_path)
                audio = video.audio
                
                if audio is None:
                    duration = video.duration
                    audio_array = np.zeros(int(duration * self.audio_sample_rate))
                else:
                    audio_array = audio.to_soundarray(fps=self.audio_sample_rate)
                    if len(audio_array.shape) > 1:
                        audio_array = np.mean(audio_array, axis=1)
                
                video.close()
                if audio_array.size > 0 and np.max(np.abs(audio_array)) > 0:
                    audio_array = audio_array / np.max(np.abs(audio_array))
                
                return audio_array.astype(np.float32)
                
            except ImportError:
                logger.warning("MoviePy not available, using silent audio")
                return np.zeros(self.audio_sample_rate * 10, dtype=np.float32)
            except Exception as e2:
                logger.warning(f"Error extracting audio: {e2}")
                return np.zeros(self.audio_sample_rate * 10, dtype=np.float32)
    
    def _extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract mel spectrogram features"""
        target_length = self.audio_sample_rate * 10  # 10 seconds
        if len(audio) > target_length:
            audio = audio[:target_length]
        elif len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        
        return extract_mel_spectrogram(audio, self.audio_sample_rate)
    
    def _extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC features"""
        target_length = self.audio_sample_rate * 10  # 10 seconds
        if len(audio) > target_length:
            audio = audio[:target_length]
        elif len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        
        return extract_mfcc(audio, self.audio_sample_rate)
