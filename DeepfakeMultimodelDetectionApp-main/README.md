# 🎭 Multimodal Deepfake Detection System

A clean, modular, and production-ready system for verifying media authenticity. This repository integrates visual frame artifact cues (EfficientNetV2 + MultiheadAttention) with audio vocal cues (VGGish) using a cross-modal transformer fusion classifier.

---

## 🏗️ Reorganized Screaming Architecture

The codebase has been refactored into domain-centric boundaries:

*   **`app/`**: Interface launchers: CLI (`cli.py`), Streamlit dashboard UI (`streamlit_app.py`), and REST API (`api.py`).
*   **`configs/`**: Hyperparameter JSON configurations and Python training configs.
*   **`datasets/`**: Custom PyTorch dataset loader, transforms, splits, and augmentation.
*   **`models/`**: Neural network definitions (visual, audio, cross-modal fusion, and custom losses).
*   **`explainability/`**: Explainability tools: GradCAM++ heatmaps and LIME audio perturbers.
*   **`inference/`**: Core orchestrator: loaders, prediction engines, and fast predictor APIs.
*   **`processing/`**: Feature engineering: OpenCV face localization and librosa spectral extractor.
*   **`training/`**: PyTorch epoch training loops, early stopping, and metric score calculations.
*   **`reports/`**: Exports results to HTML reports and CSV logs.
*   **`tests/`**: Suite of automated validation tests.

For detailed documentation, read:
- [System Architecture](file:///d:/Deepfake%20project/DeepfakeMultimodelDetectionApp-main/DeepfakeMultimodelDetectionApp-main/Architecture.md)
- [Directory Details](file:///d:/Deepfake%20project/DeepfakeMultimodelDetectionApp-main/DeepfakeMultimodelDetectionApp-main/FolderStructure.md)
- [Model Pipeline](file:///d:/Deepfake%20project/DeepfakeMultimodelDetectionApp-main/DeepfakeMultimodelDetectionApp-main/ModelPipeline.md)
- [Explainability Details](file:///d:/Deepfake%20project/DeepfakeMultimodelDetectionApp-main/DeepfakeMultimodelDetectionApp-main/Explainability.md)
- [Training Guide](file:///d:/Deepfake%20project/DeepfakeMultimodelDetectionApp-main/DeepfakeMultimodelDetectionApp-main/TrainingGuide.md)
- [Inference Guide](file:///d:/Deepfake%20project/DeepfakeMultimodelDetectionApp-main/DeepfakeMultimodelDetectionApp-main/InferenceGuide.md)

---

## 🚀 Quick Start

### 1. Launch Streamlit Dashboard
```bash
python run.py --ui
```

### 2. Predict on Single Video via CLI
```bash
python run.py --cli predict demo_dataset/vid-1.mp4
```

### 3. Run Reorganized Verification Test Suite
```bash
python -X utf8 run.py --test
```
*(Note: Use `-X utf8` flag on Windows to prevent console emoji encoding errors)*
