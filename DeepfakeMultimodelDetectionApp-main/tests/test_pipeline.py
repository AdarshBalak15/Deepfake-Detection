import sys
import os
import torch
import unittest

# Setup path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.inference_engine import create_inference_engine

class TestPipeline(unittest.TestCase):
    
    def test_predict_video(self):
        """Verifies prediction and targeted explanations using the actual pipeline and demo video"""
        video_path = "demo_dataset/vid-1.mp4"
        if not os.path.exists(video_path):
            self.skipTest(f"Test video {video_path} not found")
            
        engine = create_inference_engine('configs/config.json')
        results = engine.predict_video(
            video_path=video_path,
            generate_explanations=True,
            save_explanations=True,
            output_dir="outputs/predictions/test_pipeline_results"
        )
        self.assertIn('class_name', results)
        self.assertIn('confidence', results)
        self.assertIn('prediction_probabilities', results)
        self.assertIn('explanations', results)
        
        if results['explanations']:
            self.assertIn('visual', results['explanations'])
            self.assertIn('audio', results['explanations'])

if __name__ == '__main__':
    unittest.main()
