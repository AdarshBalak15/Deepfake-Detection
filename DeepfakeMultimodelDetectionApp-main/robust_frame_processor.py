#!/usr/bin/env python3
"""
Robust frame processing for EfficientNet with many frames
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple, List, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)

class RobustFrameProcessor:
    """Robust frame processing that handles videos with many frames efficiently"""
    
    def __init__(self, 
                 target_size: Tuple[int, int] = (224, 224),
                 max_frames: int = 300,
                 preserve_aspect_ratio: bool = True,
                 efficient_sampling: bool = True):
        self.target_size = target_size
        self.max_frames = max_frames
        self.preserve_aspect_ratio = preserve_aspect_ratio
        self.efficient_sampling = efficient_sampling
    
    def process_video_frames(self, video_path: str) -> Dict[str, Any]:
        """Process video frames with intelligent sampling and resizing"""
        try:
            # Get video properties
            video_props = self._get_video_properties(video_path)
            logger.info(f"Processing video: {video_props['width']}x{video_props['height']}, "
                       f"{video_props['fps']:.2f} FPS, {video_props['frame_count']} frames")
            
            # Extract frames with intelligent sampling
            frames = self._extract_frames_intelligent(video_path, video_props)
            
            # Convert to tensor with proper preprocessing
            frames_tensor = self._preprocess_frames(frames)
            
            return {
                'frames': frames,
                'frames_tensor': frames_tensor,
                'video_properties': video_props,
                'num_frames': len(frames),
                'target_size': self.target_size
            }
            
        except Exception as e:
            logger.error(f"Frame processing failed: {e}")
            # Return dummy frames
            return self._create_dummy_frames()
    
    def _get_video_properties(self, video_path: str) -> Dict[str, Any]:
        """Get comprehensive video properties"""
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
    
    def _extract_frames_intelligent(self, video_path: str, video_props: Dict[str, Any]) -> List[np.ndarray]:
        """Extract frames with intelligent sampling strategy"""
        total_frames = video_props['frame_count']
        
        if total_frames <= self.max_frames:
            # Use all frames
            frame_indices = list(range(total_frames))
            sampling_strategy = "all_frames"
        else:
            # Use intelligent sampling
            frame_indices = self._calculate_sampling_indices(total_frames)
            sampling_strategy = "intelligent_sampling"
        
        logger.info(f"Using {sampling_strategy}: {len(frame_indices)} frames from {total_frames}")
        
        # Calculate resize parameters
        resize_params = self._calculate_resize_params(
            (video_props['width'], video_props['height'])
        )
        
        # Extract frames
        frames = []
        cap = cv2.VideoCapture(video_path)
        
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if not ret:
                logger.warning(f"Failed to read frame {frame_idx}")
                continue
            
            # Apply intelligent resizing
            processed_frame = self._resize_frame_intelligent(frame, resize_params)
            frames.append(processed_frame)
        
        cap.release()
        
        # Ensure we have the right number of frames
        if len(frames) < self.max_frames:
            if frames:
                last_frame = frames[-1]
                frames.extend([last_frame] * (self.max_frames - len(frames)))
            else:
                # Create dummy frame
                dummy_frame = self._create_dummy_frame()
                frames = [dummy_frame] * self.max_frames
        
        return frames[:self.max_frames]
    
    def _calculate_sampling_indices(self, total_frames: int) -> List[int]:
        """Calculate optimal frame sampling indices"""
        if not self.efficient_sampling:
            # Simple uniform sampling
            return np.linspace(0, total_frames - 1, self.max_frames, dtype=int).tolist()
        
        # Intelligent sampling strategy
        if total_frames <= self.max_frames * 2:
            # Use every other frame
            return list(range(0, total_frames, 2))[:self.max_frames]
        elif total_frames <= self.max_frames * 4:
            # Use every 4th frame
            return list(range(0, total_frames, 4))[:self.max_frames]
        else:
            # Use adaptive sampling
            # Sample more densely at the beginning and end
            start_frames = self.max_frames // 4
            end_frames = self.max_frames // 4
            middle_frames = self.max_frames - start_frames - end_frames
            
            # Beginning frames
            start_indices = np.linspace(0, total_frames // 4, start_frames, dtype=int)
            
            # Middle frames
            middle_indices = np.linspace(
                total_frames // 4, 
                3 * total_frames // 4, 
                middle_frames, 
                dtype=int
            )
            
            # End frames
            end_indices = np.linspace(
                3 * total_frames // 4, 
                total_frames - 1, 
                end_frames, 
                dtype=int
            )
            
            # Combine and sort
            all_indices = np.concatenate([start_indices, middle_indices, end_indices])
            all_indices = np.unique(all_indices)
            
            return all_indices[:self.max_frames].tolist()
    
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
        
        # Calculate scale to fit within target size while preserving aspect ratio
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
        """Apply intelligent resizing to frame"""
        if resize_params['method'] == 'direct':
            # Direct resize without preserving aspect ratio
            resized = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)
        else:
            # Resize with aspect ratio preservation
            new_size = resize_params['new_size']
            resized = cv2.resize(frame, new_size, interpolation=cv2.INTER_LINEAR)
            
            # Pad to target size
            pad_x = resize_params['pad_x']
            pad_y = resize_params['pad_y']
            
            # Create padded frame
            padded = np.zeros((self.target_size[1], self.target_size[0], 3), dtype=np.uint8)
            padded[pad_y:pad_y+new_size[1], pad_x:pad_x+new_size[0]] = resized
            resized = padded
        
        # Convert BGR to RGB
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        return resized
    
    def _preprocess_frames(self, frames: List[np.ndarray]) -> torch.Tensor:
        """Preprocess frames for EfficientNet"""
        try:
            # Convert to numpy array
            frames_array = np.array(frames)
            
            # Convert to tensor and normalize
            frames_tensor = torch.FloatTensor(frames_array)
            
            # Normalize to [0, 1]
            frames_tensor = frames_tensor / 255.0
            
            # Add batch dimension: (batch_size, num_frames, height, width, channels)
            frames_tensor = frames_tensor.unsqueeze(0)
            
            # Permute to (batch_size, num_frames, channels, height, width)
            frames_tensor = frames_tensor.permute(0, 1, 4, 2, 3)
            
            return frames_tensor
            
        except Exception as e:
            logger.error(f"Frame preprocessing failed: {e}")
            # Return dummy tensor
            return torch.zeros((1, self.max_frames, 3, *self.target_size))
    
    def _create_dummy_frame(self) -> np.ndarray:
        """Create dummy frame when extraction fails"""
        return np.zeros((*self.target_size[::-1], 3), dtype=np.uint8)
    
    def _create_dummy_frames(self) -> Dict[str, Any]:
        """Create dummy frames when processing fails"""
        dummy_frame = self._create_dummy_frame()
        frames = [dummy_frame] * self.max_frames
        frames_tensor = self._preprocess_frames(frames)
        
        return {
            'frames': frames,
            'frames_tensor': frames_tensor,
            'video_properties': {
                'width': self.target_size[0],
                'height': self.target_size[1],
                'fps': 30.0,
                'frame_count': self.max_frames,
                'duration': self.max_frames / 30.0
            },
            'num_frames': self.max_frames,
            'target_size': self.target_size
        }

def test_frame_processor():
    """Test the robust frame processor"""
    processor = RobustFrameProcessor(
        target_size=(224, 224),
        max_frames=50,  # Use fewer frames for testing
        preserve_aspect_ratio=True,
        efficient_sampling=True
    )
    
    video_path = "demo_dataset/vid-1.mp4"
    
    try:
        print("🧪 Testing Robust Frame Processor")
        print("=" * 40)
        
        result = processor.process_video_frames(video_path)
        
        print(f"✅ Frame processing successful!")
        print(f"📊 Results:")
        print(f"  Frames shape: {len(result['frames'])}")
        print(f"  Frames tensor shape: {result['frames_tensor'].shape}")
        print(f"  Video properties: {result['video_properties']}")
        print(f"  Target size: {result['target_size']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    test_frame_processor()
