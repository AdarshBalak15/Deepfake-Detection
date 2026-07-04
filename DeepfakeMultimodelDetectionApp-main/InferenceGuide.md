# Inference Guide

This document describes how to execute predictions and interpretations on deepfake media.

## 1. CLI Commands

Run inference on a single file:

```bash
python run.py --cli predict demo_dataset/vid-1.mp4
```

To run prediction on a batch folder of videos:

```bash
python run.py --cli batch demo_dataset/ --output-dir outputs/batch_runs
```

Disable explainability algorithms to speed up prediction:

```bash
python run.py --cli predict demo_dataset/vid-1.mp4 --no-explanations
```

## 2. Configuration Setup

Adjust paths and parameters in `configs/config.json`:

```json
{
  "model_paths": {
    "visual_model": "models/checkpoints/visual_model.pth",
    "audio_model": "models/checkpoints/audio_model.pth",
    "multimodal_model": "models/checkpoints/multimodal_model.pth"
  },
  "device": "auto"
}
```

- **`device`**: Set to `"cpu"`, `"cuda"`, `"mps"`, or `"auto"` (which auto-detects CUDA/MPS).

## 3. Results Output

Predictions save a summary JSON, logs to `outputs/logs/predictions.csv`, and export custom audit reports:

```
outputs/predictions/vid-1/
├── prediction_results.json   # Full predictions and coordinates dictionary
├── report.html               # Formatted HTML report
└── visual/                   # Frame GradCAM heatmaps
```
