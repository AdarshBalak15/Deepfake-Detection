# Training Guide

This guide shows how to run model training using the entrypoint.

## 1. Quick Start

Run the training pipeline using the root runner:

```bash
python run.py --train --train_videos path/to/v1.mp4 path/to/v2.mp4 --train_labels 0 1 --epochs 10 --batch_size 2
```

## 2. Advanced Parameters

The CLI supports the following arguments:

- `--train_videos`: List of video files for training (space-separated paths).
- `--train_labels`: Corresponding list of class labels (0 for Real, 1 for Deepfake).
- `--val_videos`: Optional list of validation videos.
- `--val_labels`: Corresponding list of validation labels.
- `--epochs`: Number of learning epochs (defaults to configs).
- `--batch_size`: Mini-batch size.
- `--lr`: Initial optimizer learning rate.
- `--output_dir`: Path to save training checkpoints (defaults to `models/checkpoints/`).

## 3. Training Loop Details

- **Loss Functions**: CrossEntropy loss optimizes the logits. Check `models/losses/focal_loss.py` for class-imbalanced weights.
- **Callbacks**:
  - `ModelCheckpoint` saves the model parameters when validation performance improves.
  - `EarlyStopping` halts optimization if validation loss stalls for more than 5 epochs.
- **Random Seeds**: The seed configuration (`configs/training_config.py`) initializes reproducibility constraints.
