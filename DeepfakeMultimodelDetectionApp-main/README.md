# 🎭 Deepfake Multimodal Detection Application

A comprehensive deepfake detection system that combines visual and audio analysis using state-of-the-art deep learning models including EfficientNetV4, VGGish, and Transformer-based fusion mechanisms.

## 🌟 Features

- **Multimodal Analysis**: Combines visual and audio features for robust detection
- **Advanced Models**: 
  - EfficientNetV4 for visual deepfake detection
  - VGGish for audio deepfake detection
  - Transformer-based fusion for multimodal integration
- **Intelligent Video Processing**: 
  - Automatic handling of various video resolutions
  - Aspect ratio preservation with smart resizing
  - Optimized frame sampling for different video lengths
  - Support for multiple video formats (MP4, AVI, MOV, MKV, WebM, FLV)
- **Explainability**: 
  - GradCAM++ for visual artifact visualization
  - LIME for audio feature importance analysis
  - Ultra-simple explainability for robust operation
- **Multiple Interfaces**: Web application and command-line interface
- **Real-time Processing**: Fast inference with progress tracking
- **Batch Processing**: Analyze multiple videos simultaneously
- **Robust Error Handling**: Graceful fallbacks and comprehensive error management

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone or download the project
cd deepfakemultimodel

# Create virtual environment
python setup_environment.py

# Activate environment (Windows)
deepfake_env\Scripts\activate

# Activate environment (Linux/Mac)
source deepfake_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Edit `config.json` to specify model paths and settings:

```json
{
  "model_paths": {
    "visual_model": "path/to/visual_model.pth",
    "audio_model": "path/to/audio_model.pth",
    "multimodal_model": "path/to/multimodal_model.pth"
  },
  "processing": {
    "max_frames": 300,
    "frame_size": [224, 224],
    "audio_sample_rate": 16000
  },
  "device": "auto"
}
```

### 3. Usage

#### Web Application
```bash
python cli.py web
# Or directly
streamlit run main_app.py
```

#### Command Line Interface
```bash
# Analyze single video
python cli.py predict video.mp4

# Batch analyze directory
python cli.py batch /path/to/videos

# Analyze with custom settings
python cli.py predict video.mp4 --config custom_config.json --output-dir results
```

## 📁 Project Structure

```
deepfakemultimodel/
├── data_preprocessing.py           # Video and audio preprocessing
├── improved_video_processor.py    # Enhanced video processing with smart resizing
├── visual_model.py                # EfficientNetV4 visual model
├── audio_model.py                # VGGish audio model
├── transformer_fusion.py         # Multimodal fusion mechanism
├── explainability.py             # GradCAM++ and LIME implementations
├── ultra_simple_explainability.py # Robust explainability fallback
├── simple_explainability.py      # Simplified explainability implementation
├── utils.py                      # Utility functions and model management
├── main_app.py                   # Streamlit web application
├── cli.py                        # Command-line interface
├── config.json                   # Configuration file
├── requirements.txt              # Python dependencies
├── setup_environment.py         # Environment setup script
├── test_*.py                     # Various test scripts
├── demo.py                       # Demo script
├── fix_dependencies.py          # Dependency management
└── README.md                    # This file
```

## 🧠 Model Architecture

### Visual Model (EfficientNetV4)
- **Backbone**: EfficientNetV4 for feature extraction
- **Temporal Modeling**: 1D convolution and attention mechanisms
- **Artifact Detection**: Specialized CNN for visual artifact detection
- **Output**: Visual features + classification logits

### Audio Model (VGGish)
- **Architecture**: VGG-like CNN adapted for audio
- **Input Processing**: Mel spectrogram and MFCC features
- **Feature Extraction**: Multi-scale audio feature extraction
- **Output**: Audio features + classification logits

### Fusion Model (Transformer)
- **Cross-modal Attention**: Attention between visual and audio features
- **Positional Encoding**: Temporal position information
- **Multi-layer Fusion**: Multiple transformer layers for deep fusion
- **Output**: Fused features + final classification

## 🔍 Explainability Features

### Visual Explainability
- **GradCAM++**: Shows which regions contribute to deepfake detection
- **Frame-level Analysis**: Analyzes individual video frames
- **Artifact Visualization**: Highlights potential manipulation areas
- **Robust Fallbacks**: Ultra-simple explainability when advanced methods fail

### Audio Explainability
- **LIME**: Identifies important audio features
- **Mel Spectrogram Analysis**: Shows frequency-time importance
- **MFCC Analysis**: Analyzes cepstral feature contributions
- **Statistical Analysis**: Feature importance based on variance and statistics

### Smart Video Processing
- **Automatic Resizing**: Handles videos of any resolution
- **Aspect Ratio Preservation**: Maintains original proportions
- **Intelligent Sampling**: Optimizes frame selection for different video lengths
- **Format Support**: Works with MP4, AVI, MOV, MKV, WebM, FLV

## 📊 Usage Examples

### Web Application
1. Launch the web app: `python cli.py web`
2. Upload a video file
3. Configure settings in the sidebar
4. Click "Analyze Video"
5. View results with interactive visualizations

### Command Line
```bash
# Basic analysis
python cli.py predict sample_video.mp4

# Advanced analysis with explanations
python cli.py predict sample_video.mp4 --output-dir detailed_results

# Batch processing
python cli.py batch ./video_dataset/ --output-dir batch_results

# Skip explanations for faster processing
python cli.py predict sample_video.mp4 --no-explanations

# Test with different video formats
python cli.py predict video.avi --output-dir results
python cli.py predict video.mov --output-dir results
python cli.py predict video.mkv --output-dir results
```

## ⚙️ Configuration Options

### Model Paths
- `visual_model`: Path to pretrained visual model
- `audio_model`: Path to pretrained audio model
- `multimodal_model`: Path to pretrained fusion model

### Processing Settings
- `max_frames`: Maximum number of frames to process (default: 300)
- `frame_size`: Target frame dimensions (default: [224, 224])
- `preserve_aspect_ratio`: Maintain original aspect ratio (default: true)
- `audio_sample_rate`: Audio sampling rate (default: 16000)
- `video_formats`: Supported video formats (MP4, AVI, MOV, MKV, WebM, FLV)

### Inference Settings
- `batch_size`: Batch size for processing (default: 1)
- `generate_explanations`: Enable/disable explanation generation
- `save_explanations`: Save explanation visualizations

## 🔧 Advanced Usage

### Custom Model Training
```python
from visual_model import create_visual_model
from audio_model import create_audio_model
from transformer_fusion import create_multimodal_model

# Create models
visual_model = create_visual_model()
audio_model = create_audio_model()
multimodal_model = create_multimodal_model(visual_model, audio_model)

# Training code here...
```

### Custom Explainability
```python
from explainability import create_explainability_tools

# Create explainer
explainer = create_explainability_tools(multimodal_model)

# Generate explanations
explanations = explainer.explain_prediction(
    frames, mel_spec, mfcc, save_dir="explanations"
)
```

## 🎥 Video Processing Features

### Intelligent Resizing
The application automatically handles videos of any resolution:
- **Aspect Ratio Preservation**: Maintains original proportions when resizing
- **Smart Padding**: Adds black bars to maintain aspect ratio
- **Multiple Resize Methods**: Direct resize or aspect-ratio preserving resize
- **Format Support**: Works with MP4, AVI, MOV, MKV, WebM, FLV

### Frame Sampling
- **Adaptive Sampling**: Automatically adjusts frame selection based on video length
- **Even Distribution**: Samples frames evenly across the video duration
- **Configurable Limits**: Set maximum frames to process (default: 300)
- **Efficient Processing**: Only processes necessary frames

### Audio Processing
- **Multiple Extraction Methods**: Uses librosa with moviepy fallback
- **Format Flexibility**: Handles various audio codecs and formats
- **Silent Audio Handling**: Generates silent audio for videos without audio tracks
- **Normalization**: Automatically normalizes audio levels

## 📈 Performance Considerations

### Hardware Requirements
- **GPU**: Recommended for faster processing (CUDA-compatible)
- **RAM**: Minimum 8GB, recommended 16GB+
- **Storage**: SSD recommended for large video datasets

### Optimization Tips
- Use GPU acceleration when available
- Reduce `max_frames` for faster processing
- Disable explanations for batch processing
- Use appropriate batch sizes based on GPU memory
- Enable aspect ratio preservation for better visual quality

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in config
   - Use CPU processing: set `device: "cpu"`

2. **Model Loading Errors**
   - Check model file paths in config
   - Ensure model files are compatible

3. **Video Processing Errors**
   - Verify video file format support
   - Check file permissions and paths
   - Try different video formats if one fails

4. **Explainability Errors**
   - The system automatically falls back to ultra-simple explainability
   - Check logs for specific error messages
   - Disable explanations if issues persist: `--no-explanations`

5. **Dependency Issues**
   - Reinstall requirements: `pip install -r requirements.txt`
   - Run `python fix_dependencies.py` for missing packages
   - Check Python version compatibility

6. **Video Resolution Issues**
   - The system automatically handles different resolutions
   - Check logs for resizing information
   - Adjust `preserve_aspect_ratio` setting if needed

### Debug Mode
```bash
# Enable debug logging
export PYTHONPATH=.
python -c "import logging; logging.basicConfig(level=logging.DEBUG)"
python cli.py predict video.mp4
```

## 📚 API Reference

### Core Classes

#### `ModelManager`
- `load_model(model_type, model_path, config)`: Load models
- `save_model(model_type, save_path, additional_info)`: Save models
- `get_model(model_type)`: Get loaded model

#### `InferenceEngine`
- `predict_video(video_path, generate_explanations, save_explanations, output_dir)`: Predict deepfake

#### `ImprovedVideoProcessor`
- `process_video(video_path)`: Process video file with intelligent resizing
- `_extract_frames_intelligent(video_path, video_props)`: Extract frames with smart sampling
- `_extract_audio(video_path)`: Extract audio with fallback methods
- `_calculate_resize_params(original_size)`: Calculate optimal resize parameters
- `_resize_frame_intelligent(frame, resize_params)`: Apply intelligent resizing

#### `VideoProcessor` (Legacy)
- `process_video(video_path)`: Process video file
- `_extract_frames(video_path)`: Extract video frames
- `_extract_audio(video_path)`: Extract audio

### Model Classes

#### `VisualDeepfakeDetector`
- `forward(frames)`: Forward pass
- `predict(frames)`: Get prediction
- `get_visual_features(frames)`: Get features

#### `AudioDeepfakeDetector`
- `forward(mel_spec, mfcc)`: Forward pass
- `predict(mel_spec, mfcc)`: Get prediction
- `get_audio_features(mel_spec, mfcc)`: Get features

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- EfficientNetV4 architecture
- VGGish audio model
- Transformer attention mechanisms
- GradCAM++ and LIME explainability methods
- Streamlit for web interface

## 🧪 Testing and Utilities

### Test Scripts
- `test_final.py`: Complete application test
- `debug_shapes.py`: Tensor shape debugging
- `simple_test.py`: Quick functionality test
- `test_explainability.py`: Explainability testing
- `test_tensor_shapes.py`: Model tensor validation

### Utility Scripts
- `fix_dependencies.py`: Install missing dependencies
- `demo.py`: Demonstration script
- `setup_environment.py`: Environment setup

### Running Tests
```bash
# Test complete application
python test_final.py

# Debug tensor shapes
python debug_shapes.py

# Quick functionality test
python simple_test.py

# Test explainability features
python test_explainability.py
```

## 📞 Support

For questions, issues, or contributions:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the API documentation
- Run test scripts to diagnose issues

---

**Note**: This application is for research and educational purposes. Always verify results with additional methods and consider the limitations of deepfake detection systems.
