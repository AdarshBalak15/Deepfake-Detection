# Multimodal Deepfake Detection - System Architecture

This document describes the architectural patterns, clean boundaries, and domain designs used in the reorganized Multimodal Deepfake Detection system.

## Screaming Architecture Design

Screaming Architecture ensures that the directory layout reveals the application's domain (**Multimodal Deepfake Detection**) rather than technical execution frameworks (like Streamlit, database connections, or scripts).

```
deepfake_multimodal_detection/
├── app/                  # Application interface entrypoints (CLI, Streamlit App, REST API)
├── configs/              # Consolidated configuration files
├── datasets/             # Data loading, pre-processing, split, and augmentations
├── models/               # PyTorch network architectures (Visual, Audio, Fusion, Loss)
├── explainability/       # GradCAM++ and LIME interpretability algorithms
├── inference/            # Prediction engine coordinate layer
├── processing/           # Feature engineering extractors from raw signals
├── training/             # PyTorch training epoch workflows
├── reports/              # Summary loggers and audit reports
└── tests/                # Automated verification suites
```

## Clean Architecture Principles

```
  ┌──────────────────────────────────────────────────────────┐
  │                    Application (app/)                    │
  │     (Streamlit Dashboard, CommandLine CLI, REST API)     │
  └────────────────────────────┬─────────────────────────────┘
                               │ (calls)
                               ▼
  ┌──────────────────────────────────────────────────────────┐
  │                   Inference (inference/)                 │
  │          (Predictor, InferenceEngine, ModelManager)       │
  └──────────┬─────────────────────────────┬─────────────────┘
             │ (extracts)                  │ (evaluates)
             ▼                             ▼
  ┌──────────────────────┐      ┌────────────────────────────┐
  │ processing/          │      │ models/                    │
  │ (Video/Audio Signal) │      │ (Visual, Audio, Fusion)    │
  └──────────────────────┘      └──────────┬─────────────────┘
                                           │ (analyzes)
                                           ▼
                                ┌────────────────────────────┐
                                │ explainability/            │
                                │ (GradCAM++, LIME Audio)    │
                                └────────────────────────────┘
```

1. **Separation of Concerns**: Each package has a distinct boundary:
   - Data feature processing (`processing/`) is independent of model definitions (`models/`).
   - Interpretation logic (`explainability/`) acts on pretrained models to output explainability heatmaps.
   - User interfaces (`app/`) only orchestrate the `inference/` layer engine.
2. **Dependency Inversion**: Model configurations and paths are injected using `configs/config.json`. Raw parameters are not hardcoded inside models.
3. **Resiliency & Fallbacks**: Components fail gracefully:
   - OpenCV video processing falls back to silent track generation if audio decoders fail.
   - GradCAM++ falls back to activation-based synthetic maps if model backward passes fail.
