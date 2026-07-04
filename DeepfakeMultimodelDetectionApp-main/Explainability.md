# Explainability Framework (GradCAM++ and LIME)

This document covers the interpretability tools implemented in `explainability/`.

## 1. Visual Explainability: GradCAM++

GradCAM++ computes spatial heatmaps representing pixel importance for model decisions. It improves on standard GradCAM by weighting gradients using higher-order derivatives (second and third order):

$$w_k^c = \sum_{i} \sum_{j} \alpha_{ij}^{kc} \cdot \text{ReLU}(\frac{\partial Y^c}{\partial A_{ij}^k})$$

Where $\alpha_{ij}^{kc}$ are weighting coefficients calculated from backpropagated gradients and activations.

### Robust and Targeted Variations
- **`RobustGradCAM`**: Auto-detects layer hierarchies (last conv modules), registers dynamic hooks, and falls back to simple GradCAM or uniform maps on errors.
- **`TargetedGradCAM`**: Filters GradCAM heatmaps using face coordinates and morphological kernels to emphasize only suspicious facial contours (eyes, mouth, borders) rather than background noise.

## 2. Audio Explainability: LIME (Local Interpretable Model-agnostic Explanations)

LIME explains black-box predictions by perturbing input features and training an interpretable linear surrogate model locally around the prediction.

### Audio Perturbations
1. **Perturbation**: Binary masks randomly zero out segments of Mel Spectrograms and MFCC arrays.
2. **Surrogate Fitting**: The model scores $N$ perturbed samples. A linear regression model fits the binary mask patterns against the model's output probabilities.
3. **Weight Mapping**: The regression coefficients ($\beta$) represent feature importance and are scaled to $[0, 1]$ overlays.
