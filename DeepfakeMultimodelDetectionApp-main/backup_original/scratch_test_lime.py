import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lime import lime_tabular

class DummyAudioModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(128 * 313 + 13 * 313, 2)
    def forward(self, mel, mfcc):
        # Flatten and combine
        mel_flat = mel.reshape(mel.size(0), -1)
        mfcc_flat = mfcc.reshape(mfcc.size(0), -1)
        x = torch.cat([mel_flat, mfcc_flat], dim=1)
        return self.fc(x)

def test_lime():
    model = DummyAudioModel()
    model.eval()
    
    mel_spec = torch.randn(1, 128, 313)
    mfcc = torch.randn(1, 13, 313)
    
    mel_flat = mel_spec.flatten().cpu().numpy()
    mfcc_flat = mfcc.flatten().cpu().numpy()
    combined_features = np.concatenate([mel_flat, mfcc_flat])
    combined_features[0] = np.nan

    
    print(f"Combined features shape: {combined_features.shape}")
    
    # Create LIME explainer
    explainer = lime_tabular.LimeTabularExplainer(
        np.random.random((10, len(combined_features))),  # Reduced samples for speed
        feature_names=[f'mel_{i}' for i in range(len(mel_flat))] + 
                      [f'mfcc_{i}' for i in range(len(mfcc_flat))],
        mode='classification'
    )
    
    def predict_fn(x):
        predictions = []
        for instance in x:
            mel_reshaped = instance[:len(mel_flat)].reshape(mel_spec.shape[1:])
            mfcc_reshaped = instance[len(mel_flat):].reshape(mfcc.shape[1:])
            
            mel_tensor = torch.FloatTensor(mel_reshaped).unsqueeze(0)
            mfcc_tensor = torch.FloatTensor(mfcc_reshaped).unsqueeze(0)
            
            with torch.no_grad():
                logits = model(mel_tensor, mfcc_tensor)
                pred = F.softmax(logits, dim=1)
                predictions.append(pred.cpu().numpy())
        
        return np.vstack(predictions)
        
    print("Generating LIME explanation...")
    explanation = explainer.explain_instance(
        combined_features,
        predict_fn,
        num_features=5,
        top_labels=2
    )
    print("Success!")

if __name__ == "__main__":
    try:
        test_lime()
    except Exception as e:
        import traceback
        traceback.print_exc()
