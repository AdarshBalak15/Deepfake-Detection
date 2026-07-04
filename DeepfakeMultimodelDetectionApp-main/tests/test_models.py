import sys
import os
import torch
import unittest

# Setup path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.visual.efficientnet import create_visual_model
from models.audio.audio_encoder import create_audio_model
from models.fusion.transformer_fusion import create_multimodal_model

class TestModels(unittest.TestCase):
    
    def test_visual_model_shapes(self):
        """Checks visual detector feature and logit tensor shapes"""
        model = create_visual_model(pretrained=False, device='cpu')
        # (batch_size, num_frames, channels, height, width)
        x = torch.randn(1, 5, 3, 224, 224)
        out = model(x)
        self.assertEqual(out['visual_features'].shape, (1, 512))
        self.assertEqual(out['visual_logits'].shape, (1, 2))
        
    def test_audio_model_shapes(self):
        """Checks audio feature extractor and classification shapes"""
        model = create_audio_model(device='cpu')
        mel = torch.randn(1, 128, 313)
        mfcc = torch.randn(1, 13, 313)
        out = model(mel, mfcc)
        self.assertEqual(out['audio_features'].shape, (1, 512))
        self.assertEqual(out['audio_logits'].shape, (1, 2))
        
    def test_fusion_model_shapes(self):
        """Checks multimodal transformer fusion feature representation and veridcts shapes"""
        visual = create_visual_model(pretrained=False, device='cpu')
        audio = create_audio_model(device='cpu')
        model = create_multimodal_model(visual, audio, device='cpu')
        
        frames = torch.randn(1, 5, 3, 224, 224)
        mel = torch.randn(1, 128, 313)
        mfcc = torch.randn(1, 13, 313)
        
        out = model(frames, mel, mfcc)
        self.assertEqual(out['fused_features'].shape, (1, 512))
        self.assertEqual(out['fusion_logits'].shape, (1, 2))

if __name__ == '__main__':
    unittest.main()
