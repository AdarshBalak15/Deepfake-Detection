import cv2
import numpy as np
import os
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

def detect_face_box(frame: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Detects face bounding box. Falls back to approximate center-crop face box
    if OpenCV Haar Cascade detector fails.
    
    Returns:
        (x, y, w, h) bounding box coordinates
    """
    h, w = frame.shape[:2]
    # Default approximate center face box
    default_w = int(w * 0.6)
    default_h = int(h * 0.8)
    default_x = max(0, (w - default_w) // 2)
    default_y = max(0, (h - default_h) // 2)
    
    try:
        # Try loading OpenCV's default Haar Cascade detector
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        if os.path.exists(cascade_path):
            face_cascade = cv2.CascadeClassifier(cascade_path)
            # Try to convert frame to grayscale
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            else:
                gray = frame
            
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            if len(faces) > 0:
                # Return the largest face by area
                largest_face = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
                return tuple(int(c) for c in largest_face)
    except Exception as e:
        logger.warning(f"Haar Cascade face detection failed: {e}")
        
    return default_x, default_y, default_w, default_h

def get_approximate_face_regions(w: int, h: int) -> dict:
    """Calculates approximate facial features coordinates (eyes, nose, forehead)"""
    center_x = w // 2
    center_y = h // 2
    
    face_width = int(w * 0.6)
    face_height = int(h * 0.8)
    
    face_x1 = max(0, center_x - face_width // 2)
    face_x2 = min(w, center_x + face_width // 2)
    face_y1 = max(0, center_y - face_height // 2)
    face_y2 = min(h, center_y + face_height // 2)
    
    return {
        'face_box': (face_x1, face_y1, face_x2 - face_x1, face_y2 - face_y1),
        'eye_left': (face_x1 + int(face_width * 0.1), face_y1 + int(face_height * 0.2), int(face_width * 0.3), int(face_height * 0.2)),
        'eye_right': (face_x1 + int(face_width * 0.6), face_y1 + int(face_height * 0.2), int(face_width * 0.3), int(face_height * 0.2)),
        'nose': (face_x1 + int(face_width * 0.4), face_y1 + int(face_height * 0.3), int(face_width * 0.2), int(face_height * 0.2)),
        'forehead': (face_x1 + int(face_width * 0.2), face_y1 + int(face_height * 0.1), int(face_width * 0.6), int(face_height * 0.2)),
        'mouth': (face_x1 + int(face_width * 0.2), face_y1 + int(face_height * 0.6), int(face_width * 0.6), int(face_height * 0.2))
    }
