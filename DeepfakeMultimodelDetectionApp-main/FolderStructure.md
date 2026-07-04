# Screaming Directory layout details

Here is the exhaustive file structure index explaining each component:

*   **`app/`**: User-facing entrypoints.
    *   `cli.py`: Command Line Interface for prediction and batch directories.
    *   `streamlit_app.py`: Premium Streamlit dashboard displaying verdicts, confidence gauge, pie-charts, GradCAM frames, and LIME spectrogram outputs.
    *   `api.py`: FastAPI predict endpoint.
*   **`configs/`**: Parameter definitions.
    *   `config.json`: File paths (checkpoints, logs, data directories) and device specifications.
    *   `model_config.py`: Architecture hyper-parameters (embedding dimension, attention heads, temporal layers).
    *   `training_config.py`: Training hyperparameters (learning rate, early stopping patience, Focal Loss factors).
*   **`processing/`**: Feature extraction from raw signals.
    *   `video/`: Video processing.
        *   `face_detector.py`: OpenCV face detector region localized offsets.
        *   `frame_processor.py`: Sampling and aspect-ratio padding.
        *   `video_processor.py`: Combines visual and audio processes.
    *   `audio/`: Audio processing.
        *   `mel.py`: Mel Spectrogram converter.
        *   `mfcc.py`: Mel-Frequency Cepstral Coefficients compressor.
        *   `audio_processor.py`: Audio extractor.
*   **`models/`**: Neural network definitions.
    *   `visual/`: Visual classifier networks.
        *   `efficientnet.py`: EfficientNet visual backbone encoder.
        *   `temporal_encoder.py`: MultiheadAttention visual temporal model.
        *   `artifact_detector.py`: CNN frame artifact detector.
    *   `audio/`: Audio feature classifiers.
        *   `audio_encoder.py`: VGGish-like audio encoder.
        *   `feature_extractor.py`: Audio feature convolutional block.
    *   `fusion/`: Multimodal alignment networks.
        *   `cross_modal_attention.py`: Cross-modal multi-head attention layers.
        *   `transformer_fusion.py`: Complete Multimodal deepfake detector.
    *   `losses/`: Specialized loss functions.
        *   `focal_loss.py`: Focal Loss calculator.
        *   `weighted_bce.py`: Weighted binary cross entropy.
*   **`explainability/`**: Model explainability algorithms.
    *   `gradcam.py`: Standard & Robust GradCAM++ frame pixel importance.
    *   `lime_audio.py`: Spectrogram feature perturber using linear models.
    *   `targeted.py`: Highlights suspicious facial regions and audio frequencies.
    *   `fallback.py`: Safeguard uniform generators for explainability failures.
    *   `visualization.py`: Matplotlib overlays and spectrogram heatmaps.
*   **`inference/`**: Core orchestrator modules.
    *   `model_loader.py`: Models load/save checkpoint manager.
    *   `inference_engine.py`: Single video runner wrapper.
    *   `predictor.py`: Fast predictor without explanations.
    *   `postprocessing.py`: Prediction clean formatter.
*   **`training/`**: Model optimizer pipelines.
    *   `trainer.py`: Epoch training and validation loops.
    *   `train.py`: Command Line training workflow launcher.
    *   `metrics.py`: Computes Accuracy, F1, AUC, and Equal Error Rate (EER).
    *   `callbacks.py`: EarlyStopping and ModelCheckpoint.
*   **`reports/`**: Logging and exports.
    *   `pdf_report.py`: Exports prediction results to HTML reports.
    *   `csv_logger.py`: Appends logs of run predictions.
*   **`tests/`**: Unit test suites.
    *   `test_models.py`: Checks tensor shapes of model components.
    *   `test_explainability.py`: Checks GradCAM and LIME.
    *   `test_pipeline.py`: Pipeline prediction verification.
