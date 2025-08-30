# Model Training Guide

This guide explains how to train the YOLO object detection model and LSTM accident detection model for the Accident Detection System.

## 📋 Prerequisites

### System Requirements
- **GPU**: NVIDIA GPU with CUDA support (recommended)
- **RAM**: 16GB+ for training
- **Storage**: 50GB+ free space for datasets and models
- **Python**: 3.8+

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Verify GPU Support
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## 🎯 Training Overview

The system uses two main models:

1. **YOLO Model**: Detects vehicles, pedestrians, and objects
2. **LSTM Model**: Analyzes motion sequences to detect accidents

## 📊 Data Preparation

### Step 1: Create Sample Datasets (Quick Start)
```bash
python training/prepare_data.py --sample
```

This creates sample datasets for testing:
- `data/yolo_sample/` - Sample YOLO dataset
- `data/lstm_sample/` - Sample LSTM dataset

### Step 2: Prepare Your Own Data

#### For YOLO Training:
```bash
# From video files
python training/prepare_data.py --source /path/to/videos --type yolo

# From image directories
python training/prepare_data.py --source /path/to/images --type yolo
```

#### For LSTM Training:
```bash
# From video files
python training/prepare_data.py --source /path/to/videos --type lstm

# From existing sequences
python training/prepare_data.py --source /path/to/sequences --type lstm
```

### Step 3: Annotate Your Data

#### YOLO Annotation:
1. Install LabelImg: `pip install labelImg`
2. Run: `labelImg`
3. Set format to YOLO
4. Annotate images in `data/yolo_dataset/train/images/`
5. Save annotations in `data/yolo_dataset/train/labels/`

#### LSTM Annotation:
Organize your sequences:
```
data/lstm_dataset/
├── normal/
│   ├── normal_0001.npy
│   └── ...
└── accident/
    ├── accident_0001.npy
    └── ...
```

### Step 4: Create Annotation Guide
```bash
python training/prepare_data.py --guide
```

## 🚀 Training Models

### YOLO Training

#### Quick Start (Sample Data):
```bash
python training/train_yolo.py --data data/yolo_sample/dataset.yaml --epochs 10
```

#### Full Training:
```bash
python training/train_yolo.py \
    --data data/yolo_dataset/dataset.yaml \
    --epochs 100 \
    --batch-size 16 \
    --img-size 640 \
    --model yolov8n.pt \
    --device auto \
    --validate \
    --export
```

#### Training Parameters:
- `--epochs`: Number of training epochs (default: 100)
- `--batch-size`: Batch size (default: 16)
- `--img-size`: Input image size (default: 640)
- `--model`: Base model (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt)
- `--device`: Device to use (auto, cpu, 0, 1, etc.)

### LSTM Training

#### Quick Start (Sample Data):
```bash
python training/train_lstm.py --data data/lstm_sample --epochs 10
```

#### Full Training:
```bash
python training/train_lstm.py \
    --data data/lstm_dataset \
    --epochs 100 \
    --batch-size 32 \
    --learning-rate 0.001 \
    --hidden-size 128 \
    --num-layers 2 \
    --sequence-length 30 \
    --device auto \
    --evaluate
```

#### Training Parameters:
- `--epochs`: Number of training epochs (default: 100)
- `--batch-size`: Batch size (default: 32)
- `--learning-rate`: Learning rate (default: 0.001)
- `--hidden-size`: LSTM hidden size (default: 128)
- `--num-layers`: Number of LSTM layers (default: 2)
- `--sequence-length`: Sequence length (default: 30)

## 📈 Training Monitoring

### YOLO Training:
- Training logs: `training/outputs/accident_detection_YYYYMMDD_HHMMSS/`
- Best model: `training/outputs/.../weights/best.pt`
- Training curves: `training/outputs/.../results.png`

### LSTM Training:
- Training logs: `training/outputs/`
- Best model: `training/outputs/best_lstm_model.pth`
- Training curves: `training/outputs/training_curves.png`
- Confusion matrix: `training/outputs/confusion_matrix.png`

## 🔧 Model Configuration

### YOLO Configuration
Edit `training/train_yolo.py` to modify:
- Model architecture
- Training parameters
- Data augmentation
- Loss functions

### LSTM Configuration
Edit `training/train_lstm.py` to modify:
- Network architecture
- Feature extraction
- Training parameters
- Evaluation metrics

## 📊 Dataset Requirements

### YOLO Dataset:
- **Minimum**: 1,000 images per class
- **Recommended**: 5,000+ images per class
- **Classes**: person, bicycle, car, motorcycle, bus, truck
- **Format**: YOLO format annotations

### LSTM Dataset:
- **Minimum**: 500 sequences per class
- **Recommended**: 2,000+ sequences per class
- **Classes**: normal, accident
- **Format**: 30-frame sequences of 64-dimensional features

## 🎯 Training Tips

### For Better YOLO Performance:
1. **Data Quality**: Use high-quality, diverse images
2. **Class Balance**: Ensure equal representation of all classes
3. **Data Augmentation**: Use rotation, scaling, color jittering
4. **Transfer Learning**: Start with pre-trained weights
5. **Hyperparameter Tuning**: Experiment with learning rates and batch sizes

### For Better LSTM Performance:
1. **Sequence Quality**: Use clean, representative sequences
2. **Feature Engineering**: Extract meaningful features from frames
3. **Data Balance**: Balance normal vs accident sequences
4. **Sequence Length**: Experiment with different sequence lengths
5. **Architecture**: Try different LSTM configurations

## 🚨 Common Issues

### Out of Memory:
```bash
# Reduce batch size
python training/train_yolo.py --batch-size 8
python training/train_lstm.py --batch-size 16
```

### Slow Training:
```bash
# Use GPU
python training/train_yolo.py --device 0
python training/train_lstm.py --device 0

# Reduce image size
python training/train_yolo.py --img-size 416
```

### Poor Performance:
1. Check data quality and annotations
2. Increase dataset size
3. Adjust hyperparameters
4. Use data augmentation
5. Try different model architectures

## 📁 Output Structure

After training, your models will be saved to:
```
data/models/
├── yolov8_custom.pt          # Trained YOLO model
└── accident_detector.pth     # Trained LSTM model
```

## 🔄 Model Updates

To update models in the system:
1. Train new models using the scripts above
2. Models are automatically saved to `data/models/`
3. Restart the application to use new models

## 📚 Additional Resources

### YOLO Resources:
- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/)
- [YOLO Training Guide](https://github.com/ultralytics/ultralytics)
- [LabelImg Annotation Tool](https://github.com/tzutalin/labelImg)

### LSTM Resources:
- [PyTorch LSTM Tutorial](https://pytorch.org/tutorials/beginner/nlp/sequence_models_tutorial.html)
- [Time Series Analysis](https://machinelearningmastery.com/time-series-prediction-lstm-recurrent-neural-networks-python-keras/)

### Dataset Resources:
- [COCO Dataset](https://cocodataset.org/)
- [Open Images Dataset](https://storage.googleapis.com/openimages/web/index.html)
- [Traffic Accident Datasets](https://github.com/smallcorgi/Anticipating-Accidents)

## 🆘 Getting Help

If you encounter issues:
1. Check the logs in `training/outputs/`
2. Verify your dataset format
3. Ensure all dependencies are installed
4. Check GPU compatibility
5. Review the annotation guide

For more help, check the main project README or create an issue in the repository.
