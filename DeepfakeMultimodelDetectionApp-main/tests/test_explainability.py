import sys
import os
import torch
import unittest
import numpy as np

# Setup path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.visual.efficientnet import create_visual_model
from models.audio.audio_encoder import create_audio_model
from models.fusion.transformer_fusion import create_multimodal_model
from explainability.gradcam import RobustGradCAM
from explainability.lime_audio import RobustLIME

class TestExplainability(unittest.TestCase):
    
    def test_gradcam(self):
        """Verifies GradCAM heatmap shape overlays"""
        visual = create_visual_model(pretrained=False, device='cpu')
        gradcam = RobustGradCAM(visual)
        x = torch.randn(1, 1, 3, 224, 224)
        cam = gradcam.generate_cam(x)
        self.assertEqual(cam.shape, (224, 224))
        gradcam.cleanup()
        
    def test_lime_audio(self):
        """Verifies LIME spectral audio heatmaps shape configurations"""
        visual = create_visual_model(pretrained=False, device='cpu')
        audio = create_audio_model(device='cpu')
        multimodal = create_multimodal_model(visual, audio, device='cpu')
        
        # Use low samples for unit test speed
        lime = RobustLIME(multimodal, n_samples=5)
        mel = torch.randn(1, 128, 50)
        mfcc = torch.randn(1, 13, 50)
        
        out = lime.explain_audio(mel, mfcc)
        self.assertEqual(out['mel_importance'].shape, (128, 50))
        self.assertEqual(out['mfcc_importance'].shape, (13, 50))

if __name__ == '__main__':
    unittest.main()
