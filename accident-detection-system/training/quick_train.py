#!/usr/bin/env python3
"""
Quick Training Script for Accident Detection System
Automates the entire training process for both YOLO and LSTM models
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path
import time

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n🔄 {description}")
    print(f"Command: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False

def check_dependencies():
    """Check if required dependencies are installed"""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        'torch', 'ultralytics', 'opencv-python', 'numpy', 
        'matplotlib', 'scikit-learn', 'tqdm'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print("Please install them with: pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies are installed")
    return True

def check_gpu():
    """Check GPU availability"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✅ GPU available: {gpu_name} (Count: {gpu_count})")
            return True
        else:
            print("⚠️  No GPU detected. Training will be slower on CPU.")
            return False
    except ImportError:
        print("⚠️  PyTorch not available. GPU check skipped.")
        return False

def create_sample_datasets():
    """Create sample datasets for training"""
    print("\n📊 Creating sample datasets...")
    
    command = "python training/prepare_data.py --sample"
    return run_command(command, "Creating sample datasets")

def train_yolo_model(epochs=10, batch_size=16, img_size=640, model="yolov8n.pt"):
    """Train YOLO model"""
    print(f"\n🚗 Training YOLO model (epochs: {epochs})...")
    
    command = f"""python training/train_yolo.py \
        --data data/yolo_sample/dataset.yaml \
        --epochs {epochs} \
        --batch-size {batch_size} \
        --img-size {img_size} \
        --model {model} \
        --device auto \
        --validate \
        --export"""
    
    return run_command(command, "YOLO training")

def train_lstm_model(epochs=10, batch_size=32, learning_rate=0.001):
    """Train LSTM model"""
    print(f"\n🧠 Training LSTM model (epochs: {epochs})...")
    
    command = f"""python training/train_lstm.py \
        --data data/lstm_sample \
        --epochs {epochs} \
        --batch-size {batch_size} \
        --learning-rate {learning_rate} \
        --hidden-size 128 \
        --num-layers 2 \
        --sequence-length 30 \
        --device auto \
        --evaluate"""
    
    return run_command(command, "LSTM training")

def verify_models():
    """Verify that models were created successfully"""
    print("\n🔍 Verifying trained models...")
    
    models_dir = Path("data/models")
    yolo_model = models_dir / "yolov8_custom.pt"
    lstm_model = models_dir / "accident_detector.pth"
    
    success = True
    
    if yolo_model.exists():
        print(f"✅ YOLO model found: {yolo_model}")
    else:
        print(f"❌ YOLO model not found: {yolo_model}")
        success = False
    
    if lstm_model.exists():
        print(f"✅ LSTM model found: {lstm_model}")
    else:
        print(f"❌ LSTM model not found: {lstm_model}")
        success = False
    
    return success

def show_training_results():
    """Show training results and next steps"""
    print("\n" + "="*60)
    print("🎉 TRAINING COMPLETED!")
    print("="*60)
    
    print("\n📁 Generated Files:")
    print("  • data/models/yolov8_custom.pt - Trained YOLO model")
    print("  • data/models/accident_detector.pth - Trained LSTM model")
    print("  • training/outputs/ - Training logs and visualizations")
    
    print("\n🚀 Next Steps:")
    print("  1. Test the models: python test_installation.py")
    print("  2. Start the application: streamlit run app.py")
    print("  3. Open browser to: http://localhost:8501")
    
    print("\n💡 Tips:")
    print("  • Models are automatically loaded by the application")
    print("  • You can retrain with your own data using the training scripts")
    print("  • Check training/outputs/ for detailed training metrics")
    
    print("\n📚 For more information:")
    print("  • Read training/README.md for detailed training guide")
    print("  • Check data/annotation_guide.md for data preparation")

def main():
    parser = argparse.ArgumentParser(description="Quick training for accident detection models")
    parser.add_argument("--yolo-epochs", type=int, default=10, help="YOLO training epochs")
    parser.add_argument("--lstm-epochs", type=int, default=10, help="LSTM training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--img-size", type=int, default=640, help="Image size for YOLO")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO base model")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="LSTM learning rate")
    parser.add_argument("--skip-checks", action="store_true", help="Skip dependency checks")
    parser.add_argument("--yolo-only", action="store_true", help="Train only YOLO model")
    parser.add_argument("--lstm-only", action="store_true", help="Train only LSTM model")
    
    args = parser.parse_args()
    
    print("🚨 Accident Detection System - Quick Training")
    print("="*60)
    print("This script will train both YOLO and LSTM models using sample data")
    print("For production use, prepare your own datasets first")
    print()
    
    # Check dependencies
    if not args.skip_checks:
        if not check_dependencies():
            sys.exit(1)
        
        check_gpu()
    
    # Create sample datasets
    if not create_sample_datasets():
        print("❌ Failed to create sample datasets")
        sys.exit(1)
    
    # Train models
    success = True
    
    if not args.lstm_only:
        if not train_yolo_model(args.yolo_epochs, args.batch_size, args.img_size, args.model):
            success = False
    
    if not args.yolo_only:
        if not train_lstm_model(args.lstm_epochs, args.batch_size, args.learning_rate):
            success = False
    
    # Verify models
    if success:
        if verify_models():
            show_training_results()
        else:
            print("❌ Model verification failed")
            sys.exit(1)
    else:
        print("❌ Training failed")
        sys.exit(1)

if __name__ == "__main__":
    main()
