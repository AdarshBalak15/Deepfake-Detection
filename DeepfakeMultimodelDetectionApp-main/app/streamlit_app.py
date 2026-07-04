import streamlit as st
import torch
import numpy as np
import cv2
import os
import sys
import json
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import tempfile
import logging
from typing import Dict, Any
import time
import pandas as pd

# Setup imports correctly for execution
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.inference_engine import create_inference_engine, ConfigManager
from reports.pdf_report import generate_html_report
from explainability.visualization import create_heatmap_overlay

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Premium Styling & Theme Setup
st.set_page_config(
    page_title="Multimodal Deepfake Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-header {
        font-size: 3rem;
        background: linear-gradient(135deg, #6c5ce7, #a8ff78);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #a4b0be;
        text-align: center;
        margin-bottom: 2.5rem;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.2);
        backdrop-filter: blur(4px);
        margin: 10px 0;
    }
    .badge {
        font-weight: 800;
        padding: 6px 12px;
        border-radius: 6px;
        display: inline-block;
        font-size: 1.1rem;
    }
    .badge-fake {
        background-color: #ff4757;
        color: white;
    }
    .badge-real {
        background-color: #2ed573;
        color: white;
    }
    .footer {
        text-align: center;
        margin-top: 4rem;
        padding: 1.5rem;
        color: #747d8c;
        border-top: 1px solid rgba(255, 255, 255, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# Centralized model loading
@st.cache_resource
def load_inference_engine():
    try:
        engine = create_inference_engine('configs/config.json')
        return engine
    except Exception as e:
        st.error(f"Error loading system components: {e}")
        return None

def display_video_properties(video_path: str) -> Dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {}
    info = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info['duration'] = info['frame_count'] / info['fps'] if info['fps'] > 0 else 0
    cap.release()
    return info

def create_prediction_chart(probs: Dict[str, float]) -> go.Figure:
    labels = [c.capitalize() for c in probs.keys()]
    values = list(probs.values())
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.4,
        marker=dict(colors=['#2ed573', '#ff4757'])
    )])
    
    fig.update_layout(
        title="Prediction Probabilities",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f1f2f6', size=14),
        showlegend=True,
        height=350
    )
    return fig

def main():
    st.markdown('<div class="main-header">MULTIMODAL DEEPFAKE DETECTION</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Verify video authenticity using state-of-the-art Deep Learning pipelines</div>', unsafe_allow_html=True)
    
    engine = load_inference_engine()
    if engine is None:
        st.error("Engine failed to boot. Verify configs/config.json paths.")
        return
        
    # Sidebar
    st.sidebar.image("https://img.icons8.com/nolan/128/security-shield.png", width=80)
    st.sidebar.markdown("### Config Panel")
    config_manager = ConfigManager('configs/config.json')
    
    gen_explanations = st.sidebar.checkbox("Generate Explanations (LIME / GradCAM)", value=config_manager.get('inference.generate_explanations', True))
    save_explanations = st.sidebar.checkbox("Save Explanations Logs", value=config_manager.get('inference.save_explanations', True))
    
    # Video source
    st.markdown("### 🎬 Upload video for analysis")
    uploaded_file = st.file_uploader("", type=["mp4", "avi", "mov", "mkv"])
    
    if uploaded_file is not None:
        # Create temp file
        temp_dir = tempfile.mkdtemp()
        temp_path = os.path.join(temp_dir, uploaded_file.name)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        # Display video columns
        col1, col2 = st.columns(2)
        with col1:
            st.video(temp_path)
            
        with col2:
            info = display_video_properties(temp_path)
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.write("**File properties:**")
            st.write(f"  - **Filename:** {uploaded_file.name}")
            if info:
                st.write(f"  - **Resolution:** {info['width']}x{info['height']}")
                st.write(f"  - **FPS:** {info['fps']:.2f}")
                st.write(f"  - **Duration:** {info['duration']:.2f} seconds")
                st.write(f"  - **Frame Count:** {info['frame_count']} frames")
            st.markdown('</div>', unsafe_allow_html=True)
            
        if st.button("🚀 Analyze Video"):
            with st.spinner("Decoding signals and running neural network forward pass..."):
                start_time = time.time()
                results = engine.predict_video(
                    video_path=temp_path,
                    generate_explanations=gen_explanations,
                    save_explanations=save_explanations,
                    output_dir=os.path.join("outputs/predictions", uploaded_file.name.split('.')[0])
                )
                duration = time.time() - start_time
                
            st.success(f"Analysis completed in {duration:.2f} seconds!")
            
            # Results UI
            st.markdown("### 🏆 Authenticity Verdict")
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                class_name = results['class_name']
                badge_class = "badge-fake" if class_name == 'Deepfake' else "badge-real"
                st.markdown(f"Prediction verdict: <span class=\"badge {badge_class}\">{class_name}</span>", unsafe_allow_html=True)
                st.write(f"Confidence score: **{results['confidence']:.2%}**")
                st.write(f"Real Probability: `{results['prediction_probabilities']['real']:.4f}`")
                st.write(f"Deepfake Probability: `{results['prediction_probabilities']['deepfake']:.4f}`")
                
                # HTML Report compilation
                report_filepath = os.path.join("outputs/reports", f"{uploaded_file.name.split('.')[0]}_report.html")
                generate_html_report(results, report_filepath)
                
                with open(report_filepath, "r", encoding='utf-8') as f:
                    st.download_button(
                        label="📄 Download HTML Report",
                        data=f.read(),
                        file_name=f"{uploaded_file.name.split('.')[0]}_report.html",
                        mime="text/html"
                    )
                st.markdown('</div>', unsafe_allow_html=True)
                
            with res_col2:
                chart = create_prediction_chart(results['prediction_probabilities'])
                st.plotly_chart(chart, use_container_width=True)
                
            # Explainability plots
            if gen_explanations and results.get('explanations'):
                st.markdown("### 🔍 Manipulation Heatmaps")
                exps = results['explanations']
                
                tab1, tab2 = st.tabs(["Visual Heatmaps (GradCAM++)", "Audio Highlights (LIME)"])
                
                with tab1:
                    visual_exp = exps.get('visual', {})
                    if visual_exp:
                        heatmaps = visual_exp.get('targeted_heatmaps', {})
                        if heatmaps:
                            st.write("Highlighted suspicious facial zones on analyzed frames:")
                            # Grab video frames from temp path
                            from processing.video.video_processor import ImprovedVideoProcessor
                            raw_frames = ImprovedVideoProcessor(target_size=(224, 224), max_frames=100).process_video(temp_path)['frames']
                            
                            cols = st.columns(3)
                            for idx, (frame_idx, heatmap) in enumerate(heatmaps.items()):
                                col = cols[idx % 3]
                                with col:
                                    orig_frame = raw_frames[frame_idx]
                                    overlay = create_heatmap_overlay(orig_frame, heatmap, alpha=0.45)
                                    st.image(overlay, caption=f"Frame {frame_idx} Overlay", use_container_width=True)
                        else:
                            st.info("No suspicious visual artifacts detected.")
                    else:
                        st.info("Visual explainability was skipped or failed.")
                        
                with tab2:
                    audio_exp = exps.get('audio', {})
                    if audio_exp:
                        lime = audio_exp.get('lime_results', {})
                        if lime and 'mel_highlighted' in lime:
                            st.write("LIME highlights indicating regions of potential audio manipulation:")
                            
                            # Render mel spectrogram and highlighted overlay side-by-side
                            mel_spec = np.array(lime['mel_spectrogram'])
                            mel_high = np.array(lime['mel_highlighted'])
                            
                            fig = go.Figure()
                            fig.add_trace(go.Heatmap(z=mel_spec, colorscale='Viridis', name='Original'))
                            fig.update_layout(title="Audio Spectrogram Features Map", height=300)
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info("No audio manipulation patterns detected.")
                    else:
                        st.info("Audio explainability was skipped or failed.")
                        
    st.markdown('<div class="footer">Deepfake Multimodal Detection System | Screaming Architecture Reorganization</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
