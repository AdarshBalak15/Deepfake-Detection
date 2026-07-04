#!/usr/bin/env python3
"""
Root Entrypoint for the Multimodal Deepfake Detection System
"""

import sys
import os
import argparse
import subprocess

def launch_streamlit(port: int, host: str):
    """Launches the Streamlit application"""
    print(f"🚀 Launching Streamlit dashboard on http://{host}:{port}")
    try:
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 'app/streamlit_app.py',
            '--server.port', str(port),
            '--server.address', host
        ])
    except KeyboardInterrupt:
        print("\n👋 Dashboard stopped by user.")

def launch_cli(cli_args):
    """Delegates args to app/cli.py"""
    from app.cli import main
    # Replace sys.argv with custom list to replicate CLI call
    sys.argv = [sys.argv[0]] + cli_args
    main()

def launch_train(train_args):
    """Delegates args to training/train.py"""
    from training.train import main
    sys.argv = [sys.argv[0]] + train_args
    main()

def run_tests():
    """Runs all unittest cases in tests/ folder"""
    import unittest
    print("🧪 Running Deepfake Reorganized Suite verification tests...")
    loader = unittest.TestLoader()
    suite = loader.discover('tests')
    
    # Run with UTF-8 support context
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)

def main():
    parser = argparse.ArgumentParser(
        description="Multimodal Deepfake Detection System Reorganized Architecture Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run dashboard UI
  python run.py --ui
  
  # Run prediction CLI
  python run.py --cli predict demo_dataset/vid-1.mp4
  
  # Run all test suites
  python run.py --test
        """
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--ui', action='store_true', help="Run the Streamlit Dashboard UI")
    group.add_argument('--cli', action='store_true', help="Run the Command Line Interface (CLI)")
    group.add_argument('--train', action='store_true', help="Run model training workflows")
    group.add_argument('--test', action='store_true', help="Run test suites under tests/")
    
    # Optional arguments for sub-launchers
    parser.add_argument('--port', type=int, default=8501, help="Dashboard port (default: 8501)")
    parser.add_argument('--host', default='localhost', help="Dashboard host address")
    
    # Capture all remaining arguments to delegate
    args, unknown_args = parser.parse_known_args()
    
    if args.ui:
        launch_streamlit(args.port, args.host)
    elif args.cli:
        launch_cli(unknown_args)
    elif args.train:
        launch_train(unknown_args)
    elif args.test:
        run_tests()

if __name__ == "__main__":
    main()
