# Deepfake Detection Modeling Pipeline

This document describes the models and multimodal alignment pipeline.

```
                   ┌───────────────────────────────────┐
                   │            Input Video            │
                   └─────────────────┬─────────────────┘
                                     │
                  ┌──────────────────┴──────────────────┐
                  ▼                                     ▼
       ┌─────────────────────┐               ┌─────────────────────┐
       │     Video Frames    │               │     Audio Track     │
       └──────────┬──────────┘               └──────────┬──────────┘
                  │                                     │
                  ▼ (Face Crop)                         ▼ (Extract Specs)
       ┌─────────────────────┐               ┌─────────────────────┐
       │   Sampled Faces     │               │  Mel + MFCC Specs   │
       └──────────┬──────────┘               └──────────┬──────────┘
                  │                                     │
                  ▼ (EfficientNet)                      ▼ (VGGish Encoder)
       ┌─────────────────────┐               ┌─────────────────────┐
       │   Frame Embeds      │               │   Audio Embeds      │
       │     (10, 512)       │               │      (1, 512)       │
       └──────────┬──────────┘               └──────────┬──────────┘
                  │                                     │
                  ▼ (Temporal Attn)                     │
       ┌─────────────────────┐                          │
       │    Visual Embed     │                          │
       │      (1, 512)       │                          │
       └──────────┬──────────┘                          │
                  │                                     │
                  └──────────────────┬──────────────────┘
                                     │
                                     ▼ (Cross-Modal Transformer)
                          ┌─────────────────────┐
                          │   Fused Embedding   │
                          │      (1, 1024)      │
                          └──────────┬──────────┘
                                     │
                                     ▼ (MLP Class Head)
                          ┌─────────────────────┐
                          │   Logits/Verdict    │
                          │   (Real vs Fake)    │
                          └─────────────────────┘
```

## 1. Visual Encoder Layer
- **Backbone**: EfficientNetV2 (`EfficientNetV4VisualEncoder` wrapping `timm`) extracts frame spatial features of shape `(batch, frames, channels, 224, 224)` into `(batch, frames, 512)`.
- **Temporal Modeling**: A Multi-Head Self-Attention temporal encoder pools the frame sequences across time into a single video descriptor vector `(batch, 512)`.

## 2. Audio Encoder Layer
- **Inputs**: Mel Spectrograms (128 frequency bins) and MFCC coefficients (13 cepstrals) are extracted from a normalized 10-second segment.
- **Backbone**: `AudioFeatureExtractor` (CNN network) merges and downsamples features into representation shapes `(batch, 512)`.

## 3. Transformer Fusion Layer
- **Cross-Modal Attention**: Embeddings are projected to `512` dimensional slots.
- **Transformer Encoder**: 6 layers of cross-modal self-attention query-key-value pairs align audio cues with visual facial regions.
- **Classification**: Fused features are concatenated and forwarded to a multi-layer perceptron (MLP) head outputting two logits representing `[Real, Deepfake]`.
