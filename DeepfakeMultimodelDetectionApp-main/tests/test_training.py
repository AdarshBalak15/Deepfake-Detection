import sys
import os
import torch
import unittest
from torch.utils.data import DataLoader, Dataset

# Setup path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.visual.efficientnet import create_visual_model
from models.audio.audio_encoder import create_audio_model
from models.fusion.transformer_fusion import create_multimodal_model
from training.trainer import Trainer

class DummyDataset(Dataset):
    def __len__(self):
        return 2
    def __getitem__(self, idx):
        return {
            'frames': torch.randn(5, 3, 224, 224),
            'mel_spectrogram': torch.randn(128, 50),
            'mfcc': torch.randn(13, 50),
            'label': torch.tensor([1], dtype=torch.long)
        }

class TestTraining(unittest.TestCase):
    
    def test_trainer_epoch(self):
        """Verifies training step and validation loop calculations"""
        visual = create_visual_model(pretrained=False, device='cpu')
        audio = create_audio_model(device='cpu')
        multimodal = create_multimodal_model(visual, audio, device='cpu')
        
        optimizer = torch.optim.Adam(multimodal.parameters(), lr=1e-4)
        criterion = torch.nn.CrossEntropyLoss()
        
        trainer = Trainer(multimodal, optimizer, criterion, torch.device('cpu'))
        dataset = DummyDataset()
        loader = DataLoader(dataset, batch_size=1)
        
        loss = trainer.train_epoch(loader)
        self.assertGreater(loss, 0.0)
        
        val_metrics = trainer.validate(loader)
        self.assertIn('accuracy', val_metrics)
        self.assertIn('loss', val_metrics)

if __name__ == '__main__':
    unittest.main()
