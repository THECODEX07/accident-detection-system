#!/usr/bin/env python3
"""
Setup Installation Script for Accident Detection System
Helps resolve common installation issues and sets up the environment
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ is required")
        return False
    
    print("✅ Python version is compatible")
    return True

def check_system():
    """Check system information"""
    print(f"System: {platform.system()}")
    print(f"Architecture: {platform.machine()}")
    print(f"Processor: {platform.processor()}")

def install_packages():
    """Install required packages"""
    print("\n📦 Installing packages...")
    
    # Try minimal requirements first
    print("Installing minimal requirements...")
    result = subprocess.run([
        sys.executable, "-m", "pip", "install", "-r", "requirements_minimal.txt"
    ], capture_output=True, text=True)
    
    if result.returncode == 0:
        print("✅ Minimal requirements installed successfully")
        return True
    else:
        print("❌ Failed to install minimal requirements")
        print("Error:", result.stderr)
        
        # Try installing packages one by one
        print("\nTrying to install packages individually...")
        packages = [
            "torch", "torchvision", "ultralytics", "opencv-python", 
            "numpy", "scikit-learn", "streamlit", "sqlalchemy", 
            "pandas", "matplotlib", "python-dotenv", "pydantic", 
            "loguru", "tqdm", "requests"
        ]
        
        failed_packages = []
        for package in packages:
            print(f"Installing {package}...")
            result = subprocess.run([
                sys.executable, "-m", "pip", "install", package
            ], capture_output=True, text=True)
            
            if result.returncode != 0:
                failed_packages.append(package)
                print(f"❌ Failed to install {package}")
            else:
                print(f"✅ Installed {package}")
        
        if failed_packages:
            print(f"\n❌ Failed to install: {', '.join(failed_packages)}")
            return False
        
        return True

def create_directories():
    """Create necessary directories"""
    print("\n📁 Creating directories...")
    
    directories = [
        "data", "data/models", "data/samples", "logs", 
        "incidents", "recordings", "temp", "training/outputs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {directory}")

def setup_environment():
    """Setup environment file"""
    print("\n⚙️ Setting up environment...")
    
    if not Path(".env").exists():
        # Copy from example
        if Path("env.example").exists():
            import shutil
            shutil.copy("env.example", ".env")
            print("✅ Created .env file from env.example")
        else:
            # Create basic .env
            env_content = """# Accident Detection System Configuration
DATABASE_URL=sqlite:///accidents.db
DETECTION_CONFIDENCE=0.5
ACCIDENT_THRESHOLD=0.7
FRAME_RATE=30
BUFFER_SIZE=60
DEBUG_MODE=True
LOG_LEVEL=INFO
DASHBOARD_PORT=8501
DASHBOARD_HOST=0.0.0.0
ENABLE_WEBCAM=True
ENABLE_FILE_UPLOAD=True
USE_GPU=True
BATCH_SIZE=4
NUM_WORKERS=2
"""
            with open(".env", "w") as f:
                f.write(env_content)
            print("✅ Created basic .env file")

def test_imports():
    """Test if all required packages can be imported"""
    print("\n🧪 Testing imports...")
    
    packages = [
        "torch", "torchvision", "ultralytics", "cv2", "numpy", 
        "sklearn", "streamlit", "sqlalchemy", "pandas", 
        "matplotlib", "dotenv", "pydantic", "loguru", "tqdm"
    ]
    
    failed_imports = []
    for package in packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package}")
        except ImportError as e:
            print(f"❌ {package}: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\n❌ Failed imports: {', '.join(failed_imports)}")
        return False
    
    print("✅ All imports successful")
    return True

def download_models():
    """Download pre-trained models"""
    print("\n📥 Downloading models...")
    
    try:
        from ultralytics import YOLO
        
        # Download YOLO model
        print("Downloading YOLOv8n model...")
        model = YOLO('yolov8n.pt')
        
        # Save to models directory
        model_path = Path("data/models/yolov8n.pt")
        if not model_path.exists():
            import shutil
            shutil.copy(model.ckpt_path, model_path)
        
        print("✅ YOLO model downloaded")
        return True
        
    except Exception as e:
        print(f"❌ Failed to download models: {e}")
        return False

def main():
    """Main setup function"""
    print("🚨 Accident Detection System - Installation Setup")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Check system
    check_system()
    
    # Install packages
    if not install_packages():
        print("\n❌ Package installation failed")
        print("Try installing manually:")
        print("pip install torch torchvision ultralytics opencv-python numpy scikit-learn streamlit")
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Setup environment
    setup_environment()
    
    # Test imports
    if not test_imports():
        print("\n❌ Import test failed")
        sys.exit(1)
    
    # Download models
    download_models()
    
    print("\n" + "=" * 60)
    print("🎉 Installation completed successfully!")
    print("=" * 60)
    
    print("\n🚀 Next steps:")
    print("1. Test the installation: python test_installation.py")
    print("2. Start the application: streamlit run app.py")
    print("3. Open browser to: http://localhost:8501")
    
    print("\n💡 Tips:")
    print("• If you encounter issues, try: pip install --upgrade pip")
    print("• For GPU support, install: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
    print("• Check the logs in the 'logs' directory if something goes wrong")

if __name__ == "__main__":
    main()
