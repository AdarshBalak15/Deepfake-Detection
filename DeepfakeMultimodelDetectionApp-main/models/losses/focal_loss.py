import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """Focal Loss implementation for handling target class imbalance"""
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Calculates focal loss
        
        Args:
            inputs: Model logits (unnormalized output)
            targets: Multi-hot or index targets
        """
        # Convert targets to one-hot if they are class indices
        if inputs.shape != targets.shape:
            # Assume binary classification class indices
            targets_one_hot = F.one_hot(targets.squeeze(-1), num_classes=inputs.size(-1)).float()
        else:
            targets_one_hot = targets.float()
            
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets_one_hot, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss
