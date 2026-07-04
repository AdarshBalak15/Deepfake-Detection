import sys
import os
import unittest

# Setup path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class TestStreamlitApp(unittest.TestCase):
    
    def test_imports(self):
        """Verifies all Streamlit dashboard visual component imports load successfully"""
        try:
            import streamlit as st
            import plotly
            import cv2
            import numpy
            import torch
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Required Streamlit dashboard dependencies missing: {e}")

if __name__ == '__main__':
    unittest.main()
