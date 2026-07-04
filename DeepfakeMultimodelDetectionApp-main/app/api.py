import os
import sys
from typing import Optional
import logging

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
except ImportError:
    # Fallback/mock if fastapi is not installed
    class FastAPI:
        def __init__(self, *args, **kwargs): pass
        def post(self, *args, **kwargs):
            return lambda fn: fn
    class BaseModel: pass
    class HTTPException(Exception): pass

# Add parent directory to path for absolute imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.inference_engine import create_inference_engine

logger = logging.getLogger(__name__)
app = FastAPI(title="Multimodal Deepfake Detection API")

inference_engine = None

def get_engine():
    global inference_engine
    if inference_engine is None:
        inference_engine = create_inference_engine('configs/config.json')
    return inference_engine

@app.post("/predict")
async def predict_api(video_path: str, generate_explanations: bool = False):
    """Predict deepfake status of a video from path"""
    if not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail=f"Video file not found: {video_path}")
        
    try:
        engine = get_engine()
        results = engine.predict_video(
            video_path=video_path,
            generate_explanations=generate_explanations,
            save_explanations=False
        )
        # Remove raw non-serializable objects
        if 'explanations' in results and results['explanations'] is not None:
            # Clean explanation values
            results['explanations'] = {k: "Serialized explanations maps" for k in results['explanations'].keys()}
        return results
    except Exception as e:
        logger.error(f"API prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
