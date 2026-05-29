import streamlit as st
import torch
import numpy as np
import cv2
import os
import json
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import tempfile
import logging
from typing import Dict, Any
import time
import pandas as pd

# Import our modules
from utils import create_inference_engine, ConfigManager
from explainability import create_explainability_tools

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Deepfake Multimodal Detection",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load models with caching"""
    try:
        inference_engine = create_inference_engine()
        return inference_engine
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None

def display_video_info(video_path: str) -> Dict[str, Any]:
    """Display video information"""
    cap = cv2.VideoCapture(video_path)
    
    info = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
    }
    
    cap.release()
    return info

def create_prediction_chart(prediction_probabilities: Dict[str, float]) -> go.Figure:
    """Create prediction probability chart"""
    labels = list(prediction_probabilities.keys())
    values = list(prediction_probabilities.values())
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.3,
        marker_colors=['#2ecc71', '#e74c3c']
    )])
    
    fig.update_layout(
        title="Prediction Probabilities",
        font=dict(size=16),
        showlegend=True,
        height=400
    )
    
    return fig

def create_confidence_gauge(confidence: float) -> go.Figure:
    """Create confidence gauge"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=confidence * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Confidence Level (%)"},
        delta={'reference': 50},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 50], 'color': "lightgray"},
                {'range': [50, 80], 'color': "yellow"},
                {'range': [80, 100], 'color': "green"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig

def display_explanations(explanations: Dict[str, Any]):
    """Display explanation results"""
    if not explanations:
        st.warning("No explanations available")
        return
    
    st.markdown("### 🔍 Explanation Results")
    
    # Prediction info
    prediction_info = explanations.get('prediction', {})
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Predicted Class", prediction_info.get('class_name', 'Unknown'))
    
    with col2:
        st.metric("Confidence", f"{prediction_info.get('confidence', 0):.2%}")
    
    with col3:
        st.metric("Model", "Multimodal")
    
    # Visual explanations
    if 'visual' in explanations:
        st.markdown("#### Visual Analysis")
        visual_explanations = explanations['visual']
        
        if visual_explanations:
            st.info(f"Analyzed {len(visual_explanations)} frames for visual artifacts")
            
            # Display frame explanations
            for frame_idx, heatmap in visual_explanations.items():
                st.write(f"**Frame {frame_idx}:**")
                
                # Create heatmap visualization
                fig = px.imshow(heatmap, color_continuous_scale='hot')
                fig.update_layout(
                    title=f"Heatmap for Frame {frame_idx}",
                    width=400,
                    height=300
                )
                st.plotly_chart(fig, use_container_width=True)
    
    # Audio explanations
    if 'audio' in explanations:
        st.markdown("#### Audio Analysis")
        audio_explanations = explanations['audio']
        
        if audio_explanations:
            st.info("Audio features analyzed using LIME")
            
            # Display feature importance
            mel_importance = audio_explanations.get('mel_importance', [])
            mfcc_importance = audio_explanations.get('mfcc_importance', [])
            
            if mel_importance:
                st.write("**Mel Spectrogram Feature Importance:**")
                mel_data = [(item[0], abs(item[1])) for item in mel_importance[:10]]
                mel_df = pd.DataFrame(mel_data, columns=['Feature', 'Importance'])
                st.bar_chart(mel_df.set_index('Feature'))
            
            if mfcc_importance:
                st.write("**MFCC Feature Importance:**")
                mfcc_data = [(item[0], abs(item[1])) for item in mfcc_importance[:10]]
                mfcc_df = pd.DataFrame(mfcc_data, columns=['Feature', 'Importance'])
                st.bar_chart(mfcc_df.set_index('Feature'))

def main():
    """Main application"""
    
    # Header
    st.markdown('<h1 class="main-header">🎭 Deepfake Multimodal Detection</h1>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <p style="font-size: 1.2rem; color: #666;">
            Advanced deepfake detection using EfficientNetV4, VGGish, and Transformer Fusion
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.markdown("## ⚙️ Configuration")
    
    # Model settings
    st.sidebar.markdown("### Model Settings")
    generate_explanations = st.sidebar.checkbox("Generate Explanations", value=True)
    save_results = st.sidebar.checkbox("Save Results", value=False)
    
    # Device selection
    device_options = ['auto', 'cpu', 'cuda']
    selected_device = st.sidebar.selectbox("Device", device_options, index=0)
    
    # Load models
    with st.spinner("Loading models..."):
        inference_engine = load_models()
    
    if inference_engine is None:
        st.error("Failed to load models. Please check your configuration.")
        return
    
    # Main content
    st.markdown('<h2 class="sub-header">📹 Video Upload</h2>', unsafe_allow_html=True)
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=['mp4', 'avi', 'mov', 'mkv', 'webm'],
        help="Upload a video file to analyze for deepfake detection"
    )
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
            tmp_file.write(uploaded_file.read())
            video_path = tmp_file.name
        
        try:
            # Display video info
            st.markdown("### 📊 Video Information")
            video_info = display_video_info(video_path)
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Duration", f"{video_info['duration']:.1f}s")
            
            with col2:
                st.metric("FPS", f"{video_info['fps']:.1f}")
            
            with col3:
                st.metric("Resolution", f"{video_info['width']}x{video_info['height']}")
            
            with col4:
                st.metric("Frames", video_info['frame_count'])
            
            # Display video preview
            st.markdown("### 🎬 Video Preview")
            st.video(uploaded_file)
            
            # Analysis button
            st.markdown("### 🔍 Analysis")
            
            col1, col2 = st.columns([1, 3])
            
            with col1:
                analyze_button = st.button("🚀 Analyze Video", type="primary", use_container_width=True)
            
            with col2:
                st.info("Click the button to start deepfake detection analysis")
            
            if analyze_button:
                # Create output directory if saving results
                output_dir = None
                if save_results:
                    output_dir = f"results_{int(time.time())}"
                    os.makedirs(output_dir, exist_ok=True)
                
                # Progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    # Update progress
                    progress_bar.progress(20)
                    status_text.text("Processing video...")
                    
                    # Run prediction
                    results = inference_engine.predict_video(
                        video_path=video_path,
                        generate_explanations=generate_explanations,
                        save_explanations=save_results,
                        output_dir=output_dir
                    )
                    
                    progress_bar.progress(80)
                    status_text.text("Generating visualizations...")
                    
                    # Display results
                    st.markdown("### 📈 Analysis Results")
                    
                    # Main prediction
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### 🎯 Prediction")
                        
                        prediction_class = results['class_name']
                        confidence = results['confidence']
                        
                        if prediction_class == 'Deepfake':
                            st.markdown('<div class="warning-box">', unsafe_allow_html=True)
                            st.warning(f"⚠️ **DEEPFAKE DETECTED**")
                            st.write(f"Confidence: {confidence:.2%}")
                            st.markdown('</div>', unsafe_allow_html=True)
                        else:
                            st.markdown('<div class="success-box">', unsafe_allow_html=True)
                            st.success(f"✅ **REAL VIDEO**")
                            st.write(f"Confidence: {confidence:.2%}")
                            st.markdown('</div>', unsafe_allow_html=True)
                    
                    with col2:
                        # Prediction chart
                        prediction_chart = create_prediction_chart(results['prediction_probabilities'])
                        st.plotly_chart(prediction_chart, use_container_width=True)
                    
                    # Confidence gauge
                    st.markdown("#### 📊 Confidence Level")
                    confidence_gauge = create_confidence_gauge(confidence)
                    st.plotly_chart(confidence_gauge, use_container_width=True)
                    
                    # Detailed results
                    st.markdown("#### 📋 Detailed Results")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.json({
                            "Predicted Class": results['class_name'],
                            "Confidence": f"{confidence:.4f}",
                            "Real Probability": f"{results['prediction_probabilities']['real']:.4f}",
                            "Deepfake Probability": f"{results['prediction_probabilities']['deepfake']:.4f}"
                        })
                    
                    with col2:
                        st.json({
                            "Analysis Time": results['timestamp'],
                            "Video Path": os.path.basename(results['video_path']),
                            "Explanations Generated": generate_explanations,
                            "Results Saved": save_results
                        })
                    
                    # Display explanations
                    if generate_explanations and 'explanations' in results:
                        display_explanations(results['explanations'])
                    
                    progress_bar.progress(100)
                    status_text.text("Analysis complete!")
                    
                    # Success message
                    st.success("✅ Analysis completed successfully!")
                    
                    if save_results:
                        st.info(f"📁 Results saved to: {output_dir}")
                
                except Exception as e:
                    st.error(f"❌ Error during analysis: {e}")
                    logger.error(f"Analysis error: {e}")
                
                finally:
                    # Clean up temporary file
                    if os.path.exists(video_path):
                        os.unlink(video_path)
        
        except Exception as e:
            st.error(f"Error processing video: {e}")
            logger.error(f"Video processing error: {e}")
    
    else:
        # Instructions
        st.markdown("### 📝 Instructions")
        st.markdown("""
        1. **Upload a video file** using the file uploader above
        2. **Configure settings** in the sidebar (optional)
        3. **Click "Analyze Video"** to start the detection process
        4. **View results** including predictions and explanations
        
        ### 🔧 Features
        - **Multimodal Analysis**: Combines visual and audio features
        - **Advanced Models**: Uses EfficientNetV4 and VGGish architectures
        - **Transformer Fusion**: Advanced feature fusion mechanism
        - **Explainability**: GradCAM++ and LIME for artifact visualization
        - **Real-time Processing**: Fast inference with progress tracking
        """)
        
        # Model information
        st.markdown("### 🧠 Model Information")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **Visual Model**
            - EfficientNetV4 backbone
            - Temporal attention mechanism
            - Artifact detection
            """)
        
        with col2:
            st.markdown("""
            **Audio Model**
            - VGGish architecture
            - Mel spectrogram analysis
            - MFCC feature extraction
            """)
        
        with col3:
            st.markdown("""
            **Fusion Model**
            - Transformer-based fusion
            - Cross-modal attention
            - Multimodal classification
            """)

if __name__ == "__main__":
    main()
