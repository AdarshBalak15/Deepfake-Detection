import cv2
import librosa
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
import os
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings("ignore")

class VideoPreprocessor:
    """Preprocesses video files for deepfake detection"""
    
    def __init__(self, frame_size: Tuple[int, int] = (224, 224), 
                 audio_sample_rate: int = 16000,
                 max_frames: int = 300):
        self.frame_size = frame_size
        self.audio_sample_rate = audio_sample_rate
        self.max_frames = max_frames
    
    def extract_frames(self, video_path: str) -> np.ndarray:
        """Extract frames from video file"""
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while len(frames) < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize frame
            frame = cv2.resize(frame, self.frame_size)
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        
        cap.release()
        
        # Pad or truncate to max_frames
        if len(frames) < self.max_frames:
            # Pad with last frame
            last_frame = frames[-1] if frames else np.zeros((*self.frame_size, 3), dtype=np.uint8)
            frames.extend([last_frame] * (self.max_frames - len(frames)))
        else:
            frames = frames[:self.max_frames]
        
        return np.array(frames)
    
    def extract_audio(self, video_path: str) -> np.ndarray:
        """Extract audio from video file"""
        try:
            # Try using librosa first (more reliable)
            import librosa
            audio_array, sr = librosa.load(video_path, sr=self.audio_sample_rate)
            return audio_array.astype(np.float32)
            
        except Exception as e:
            print(f"Error extracting audio with librosa: {e}")
            
            try:
                # Fallback to moviepy if available
                import moviepy.editor as mp
                video = mp.VideoFileClip(video_path)
                audio = video.audio
                
                if audio is None:
                    # Generate silent audio if no audio track
                    duration = video.duration
                    audio_array = np.zeros(int(duration * self.audio_sample_rate))
                else:
                    # Extract audio array
                    audio_array = audio.to_soundarray(fps=self.audio_sample_rate)
                    if len(audio_array.shape) > 1:
                        # Convert stereo to mono
                        audio_array = np.mean(audio_array, axis=1)
                
                video.close()
                audio.close()
                
                # Normalize audio
                if np.max(np.abs(audio_array)) > 0:
                    audio_array = audio_array / np.max(np.abs(audio_array))
                
                return audio_array.astype(np.float32)
                
            except ImportError:
                print("MoviePy not available, using silent audio")
                # Return silent audio
                return np.zeros(self.audio_sample_rate * 10, dtype=np.float32)
            except Exception as e:
                print(f"Error extracting audio: {e}")
                # Return silent audio
                return np.zeros(self.audio_sample_rate * 10, dtype=np.float32)
    
    def _extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract mel spectrogram features"""
        # Ensure audio is the right length
        target_length = self.audio_sample_rate * 10  # 10 seconds
        if len(audio) > target_length:
            audio = audio[:target_length]
        elif len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        
        # Extract mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.audio_sample_rate,
            n_mels=128,
            hop_length=512,
            n_fft=2048
        )
        
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db
    
    def _extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC features"""
        target_length = self.audio_sample_rate * 10
        if len(audio) > target_length:
            audio = audio[:target_length]
        elif len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.audio_sample_rate,
            n_mfcc=13,
            hop_length=512
        )
        
        return mfcc

    def preprocess_video(self, video_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Preprocess video file and return frames and audio"""
        frames = self.extract_frames(video_path)
        audio = self.extract_audio(video_path)
        
        return frames, audio

class AudioFeatureExtractor:
    """Extract audio features for VGGish model"""
    
    def __init__(self, sample_rate: int = 16000, hop_length: int = 512):
        self.sample_rate = sample_rate
        self.hop_length = hop_length
    
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract mel spectrogram features"""
        # Ensure audio is the right length
        target_length = self.sample_rate * 10  # 10 seconds
        if len(audio) > target_length:
            audio = audio[:target_length]
        elif len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        
        # Extract mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=128,
            hop_length=self.hop_length,
            n_fft=2048
        )
        
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db
    
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC features"""
        target_length = self.sample_rate * 10
        if len(audio) > target_length:
            audio = audio[:target_length]
        elif len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=13,
            hop_length=self.hop_length
        )
        
        return mfcc

class DeepfakeDataset(Dataset):
    """Dataset class for deepfake detection"""
    
    def __init__(self, video_paths: List[str], labels: List[int], 
                 preprocessor: VideoPreprocessor, audio_extractor: AudioFeatureExtractor):
        self.video_paths = video_paths
        self.labels = labels
        self.preprocessor = preprocessor
        self.audio_extractor = audio_extractor
    
    def __len__(self):
        return len(self.video_paths)
    
    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        
        try:
            # Extract frames and audio
            frames, audio = self.preprocessor.preprocess_video(video_path)
            
            # Extract audio features
            mel_spec = self.audio_extractor.extract_mel_spectrogram(audio)
            mfcc = self.audio_extractor.extract_mfcc(audio)
            
            # Convert to tensors
            frames_tensor = torch.FloatTensor(frames).permute(0, 3, 1, 2) / 255.0
            mel_spec_tensor = torch.FloatTensor(mel_spec)
            mfcc_tensor = torch.FloatTensor(mfcc)
            
            return {
                'frames': frames_tensor,
                'mel_spectrogram': mel_spec_tensor,
                'mfcc': mfcc_tensor,
                'label': torch.LongTensor([label])
            }
            
        except Exception as e:
            print(f"Error processing {video_path}: {e}")
            # Return dummy data
            frames_tensor = torch.zeros(300, 3, 224, 224)
            mel_spec_tensor = torch.zeros(128, 313)
            mfcc_tensor = torch.zeros(13, 313)
            
            return {
                'frames': frames_tensor,
                'mel_spectrogram': mel_spec_tensor,
                'mfcc': mfcc_tensor,
                'label': torch.LongTensor([label])
            }

def create_data_loader(video_paths: List[str], labels: List[int], 
                      batch_size: int = 1, shuffle: bool = False) -> DataLoader:
    """Create data loader for deepfake detection"""
    preprocessor = VideoPreprocessor()
    audio_extractor = AudioFeatureExtractor()
    dataset = DeepfakeDataset(video_paths, labels, preprocessor, audio_extractor)
    
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
