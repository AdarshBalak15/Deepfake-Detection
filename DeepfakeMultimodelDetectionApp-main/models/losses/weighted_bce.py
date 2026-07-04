import torch
import torch.nn as nn
import torch.nn.functional as F

class WeightedBCELoss(nn.Module):
    """Weighted Binary Cross Entropy Loss"""
    
    def __init__(self, pos_weight: torch.Tensor = None, reduction: str = 'mean'):
        super(WeightedBCELoss, self).__init__()
        self.register_buffer('pos_weight', pos_weight)
        self.reduction = reduction
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Calculates weighted BCE loss
        """
        if inputs.shape != targets.shape:
            # Convert targets to one-hot if binary class indices
            targets_one_hot = F.one_hot(targets.squeeze(-1), num_classes=inputs.size(-1)).float()
        else:
            targets_one_hot = targets.float()
            
        bce = F.binary_cross_entropy_with_logits(
            inputs, 
            targets_one_hot, 
            pos_weight=self.pos_weight, 
            reduction=self.reduction
        )
        return bce
