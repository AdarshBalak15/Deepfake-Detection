#!/usr/bin/env python3
"""
Quick fix script to install missing dependencies
"""

import subprocess
import sys
import os

def install_missing_dependencies():
    """Install missing dependencies"""
    print("🔧 Installing missing dependencies...")
    
    missing_packages = [
        "moviepy>=1.0.3",
        "huggingface-hub>=0.16.0", 
        "safetensors>=0.3.0"
    ]
    
    for package in missing_packages:
        print(f"Installing {package}...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ {package} installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {package}: {e}")
            return False
    
    return True

def main():
    """Main function"""
    print("🎭 Deepfake Detection - Dependency Fix")
    print("=" * 40)
    
    # Check if we're in virtual environment
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("✅ Virtual environment detected")
    else:
        print("⚠️  Not in virtual environment. Consider activating your virtual environment first.")
    
    # Install missing dependencies
    success = install_missing_dependencies()
    
    if success:
        print("\n🎉 Dependencies installed successfully!")
        print("\n🚀 Next steps:")
        print("   1. Run test again: python test_installation.py")
        print("   2. Launch web app: python cli.py web")
        print("   3. Run demo: python demo.py")
    else:
        print("\n❌ Some dependencies failed to install.")
        print("Try running manually:")
        print("   pip install moviepy huggingface-hub safetensors")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
