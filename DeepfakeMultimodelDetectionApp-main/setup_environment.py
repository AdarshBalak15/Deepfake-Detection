# Deepfake Multimodal Detection Application
# Environment Setup Script

import subprocess
import sys
import os

def create_environment():
    """Create virtual environment and install dependencies"""
    print("Creating virtual environment...")
    subprocess.run([sys.executable, "-m", "venv", "deepfake_env"], check=True)
    
    # Determine the correct pip path based on OS
    if os.name == 'nt':  # Windows
        pip_path = "deepfake_env/Scripts/pip"
        python_path = "deepfake_env/Scripts/python"
    else:  # Unix/Linux/MacOS
        pip_path = "deepfake_env/bin/pip"
        python_path = "deepfake_env/bin/python"
    
    print("Installing dependencies...")
    subprocess.run([pip_path, "install", "--upgrade", "pip"], check=True)
    subprocess.run([pip_path, "install", "-r", "requirements.txt"], check=True)
    
    print("Environment created successfully!")
    print(f"To activate: {'deepfake_env\\Scripts\\activate' if os.name == 'nt' else 'source deepfake_env/bin/activate'}")

if __name__ == "__main__":
    create_environment()
