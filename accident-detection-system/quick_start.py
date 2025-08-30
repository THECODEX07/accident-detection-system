#!/usr/bin/env python3
"""
Quick Start Script for Accident Detection System
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    return True

def check_dependencies():
    """Check if required system dependencies are installed"""
    print("\nChecking system dependencies...")
    
    # Check for pip
    if shutil.which('pip') is None:
        print("❌ pip is not installed")
        return False
    print("✅ pip is available")
    
    # Check for git
    if shutil.which('git') is None:
        print("⚠️  git is not installed (optional)")
    else:
        print("✅ git is available")
    
    return True

def create_virtual_environment():
    """Create virtual environment"""
    print("\nSetting up virtual environment...")
    
    venv_path = Path("venv")
    
    if venv_path.exists():
        print("✅ Virtual environment already exists")
        return True
    
    try:
        subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
        print("✅ Virtual environment created")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to create virtual environment: {e}")
        return False

def install_dependencies():
    """Install Python dependencies"""
    print("\nInstalling Python dependencies...")
    
    # Determine pip command based on OS
    if os.name == 'nt':  # Windows
        pip_cmd = "venv\\Scripts\\pip"
    else:  # Unix/Linux/macOS
        pip_cmd = "venv/bin/pip"
    
    try:
        # Upgrade pip first
        subprocess.run([pip_cmd, "install", "--upgrade", "pip"], check=True)
        
        # Install requirements
        subprocess.run([pip_cmd, "install", "-r", "requirements.txt"], check=True)
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def setup_environment():
    """Set up environment variables"""
    print("\nSetting up environment...")
    
    env_file = Path(".env")
    env_example = Path("env.example")
    
    if env_file.exists():
        print("✅ Environment file already exists")
        return True
    
    if env_example.exists():
        try:
            shutil.copy(env_example, env_file)
            print("✅ Environment file created from template")
            print("⚠️  Please edit .env file with your configuration")
            return True
        except Exception as e:
            print(f"❌ Failed to create environment file: {e}")
            return False
    else:
        print("⚠️  No environment template found, creating basic .env file")
        try:
            with open(env_file, 'w') as f:
                f.write("# Accident Detection System Environment Variables\n")
                f.write("# Please configure these values\n\n")
                f.write("DATABASE_URL=sqlite:///accidents.db\n")
                f.write("DEBUG_MODE=False\n")
                f.write("LOG_LEVEL=INFO\n")
            print("✅ Basic environment file created")
            return True
        except Exception as e:
            print(f"❌ Failed to create environment file: {e}")
            return False

def download_models():
    """Download required models"""
    print("\nDownloading models...")
    
    models_dir = Path("data/models")
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if YOLO model exists
    yolo_model = models_dir / "yolov8n.pt"
    if yolo_model.exists():
        print("✅ YOLO model already exists")
    else:
        print("Downloading YOLOv8 model...")
        try:
            # Use pip to install ultralytics and download model
            if os.name == 'nt':  # Windows
                python_cmd = "venv\\Scripts\\python"
            else:  # Unix/Linux/macOS
                python_cmd = "venv/bin/python"
            
            # Download YOLO model
            subprocess.run([
                python_cmd, "-c", 
                "from ultralytics import YOLO; YOLO('yolov8n.pt')"
            ], check=True)
            
            # Move to models directory
            if Path("yolov8n.pt").exists():
                shutil.move("yolov8n.pt", yolo_model)
                print("✅ YOLO model downloaded")
            else:
                print("⚠️  YOLO model download failed, will be downloaded on first run")
        except Exception as e:
            print(f"⚠️  YOLO model download failed: {e}")
    
    # Create sample LSTM model
    lstm_model = models_dir / "accident_detector.pth"
    if lstm_model.exists():
        print("✅ LSTM model already exists")
    else:
        print("Creating sample LSTM model...")
        try:
            if os.name == 'nt':  # Windows
                python_cmd = "venv\\Scripts\\python"
            else:  # Unix/Linux/macOS
                python_cmd = "venv/bin/python"
            
            # Create sample model
            subprocess.run([
                python_cmd, "-c", 
                "from models.lstm_detector import AccidentLSTM; import torch; "
                "model = AccidentLSTM(); torch.save({'model_state_dict': model.state_dict()}, 'data/models/accident_detector.pth')"
            ], check=True)
            print("✅ Sample LSTM model created")
        except Exception as e:
            print(f"⚠️  LSTM model creation failed: {e}")
    
    return True

def run_tests():
    """Run installation tests"""
    print("\nRunning installation tests...")
    
    try:
        if os.name == 'nt':  # Windows
            python_cmd = "venv\\Scripts\\python"
        else:  # Unix/Linux/macOS
            python_cmd = "venv/bin/python"
        
        result = subprocess.run([python_cmd, "test_installation.py"], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ All tests passed!")
            return True
        else:
            print("❌ Some tests failed:")
            print(result.stdout)
            print(result.stderr)
            return False
    except Exception as e:
        print(f"❌ Failed to run tests: {e}")
        return False

def start_application():
    """Start the application"""
    print("\nStarting the application...")
    
    try:
        if os.name == 'nt':  # Windows
            streamlit_cmd = "venv\\Scripts\\streamlit"
        else:  # Unix/Linux/macOS
            streamlit_cmd = "venv/bin/streamlit"
        
        print("🚀 Starting Accident Detection System...")
        print("📱 Open your browser and go to: http://localhost:8501")
        print("⏹️  Press Ctrl+C to stop the application")
        
        subprocess.run([streamlit_cmd, "run", "app.py"])
        
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Failed to start application: {e}")

def main():
    """Main quick start function"""
    print("🚨 Accident Detection System - Quick Start")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Create virtual environment
    if not create_virtual_environment():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        sys.exit(1)
    
    # Setup environment
    if not setup_environment():
        sys.exit(1)
    
    # Download models
    download_models()
    
    # Run tests
    if not run_tests():
        print("\n⚠️  Some tests failed, but you can still try to run the application")
    
    # Ask user if they want to start the application
    print("\n" + "=" * 50)
    response = input("Do you want to start the application now? (y/n): ").lower().strip()
    
    if response in ['y', 'yes']:
        start_application()
    else:
        print("\nTo start the application later, run:")
        if os.name == 'nt':  # Windows
            print("  venv\\Scripts\\streamlit run app.py")
        else:  # Unix/Linux/macOS
            print("  venv/bin/streamlit run app.py")
        print("\nOr using Docker:")
        print("  docker-compose up --build")

if __name__ == "__main__":
    main()
