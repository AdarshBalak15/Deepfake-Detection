from sklearn.model_selection import train_test_split
from typing import List, Tuple

def train_val_test_split(
    video_paths: List[str], 
    labels: List[int], 
    val_size: float = 0.1, 
    test_size: float = 0.1, 
    seed: int = 42
) -> Tuple[List[str], List[str], List[str], List[int], List[int], List[int]]:
    """Splits dataset into train, validation, and test sets with stratification"""
    # First split off test set
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        video_paths, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    
    # Calculate adjusted validation size
    adjusted_val_size = val_size / (1.0 - test_size)
    
    # Split train and validation
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths, train_val_labels, test_size=adjusted_val_size, random_state=seed, stratify=train_val_labels
    )
    
    return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels
