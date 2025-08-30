#!/usr/bin/env python3
"""
YOLO Training Script for Accident Detection System
Trains a custom YOLO model for vehicle and pedestrian detection
"""

import os
import yaml
import shutil
from pathlib import Path
from ultralytics import YOLO
import argparse
from datetime import datetime

class YOLOTrainer:
    """YOLO model trainer for accident detection"""
    
    def __init__(self, data_dir: str = "data", output_dir: str = "training/outputs"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training configuration
        self.config = {
            'model': 'yolov8n.pt',  # Base model
            'epochs': 100,
            'batch_size': 16,
            'imgsz': 640,
            'patience': 50,
            'save_period': 10,
            'device': 'auto'
        }
    
    def prepare_dataset(self, dataset_path: str, split_ratio: float = 0.8):
        """
        Prepare dataset for YOLO training
        
        Args:
            dataset_path: Path to dataset directory
            split_ratio: Train/validation split ratio
        """
        dataset_path = Path(dataset_path)
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
        
        # Create dataset structure
        yolo_dataset = self.data_dir / "yolo_dataset"
        yolo_dataset.mkdir(exist_ok=True)
        
        # Create train/val directories
        train_dir = yolo_dataset / "train"
        val_dir = yolo_dataset / "val"
        
        for dir_path in [train_dir, val_dir]:
            (dir_path / "images").mkdir(parents=True, exist_ok=True)
            (dir_path / "labels").mkdir(parents=True, exist_ok=True)
        
        # Copy and split data
        self._split_dataset(dataset_path, train_dir, val_dir, split_ratio)
        
        # Create dataset.yaml
        self._create_dataset_yaml(yolo_dataset)
        
        return yolo_dataset
    
    def _split_dataset(self, source_dir: Path, train_dir: Path, val_dir: Path, split_ratio: float):
        """Split dataset into train and validation sets"""
        import random
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(source_dir.glob(f"**/*{ext}"))
            image_files.extend(source_dir.glob(f"**/*{ext.upper()}"))
        
        # Shuffle and split
        random.shuffle(image_files)
        split_idx = int(len(image_files) * split_ratio)
        train_files = image_files[:split_idx]
        val_files = image_files[split_idx:]
        
        print(f"Found {len(image_files)} images")
        print(f"Train: {len(train_files)}, Validation: {len(val_files)}")
        
        # Copy files
        for img_file in train_files:
            self._copy_image_and_label(img_file, train_dir)
        
        for img_file in val_files:
            self._copy_image_and_label(img_file, val_dir)
    
    def _copy_image_and_label(self, img_file: Path, target_dir: Path):
        """Copy image and corresponding label file"""
        # Copy image
        shutil.copy2(img_file, target_dir / "images" / img_file.name)
        
        # Copy label (if exists)
        label_file = img_file.with_suffix('.txt')
        if label_file.exists():
            shutil.copy2(label_file, target_dir / "labels" / label_file.name)
    
    def _create_dataset_yaml(self, dataset_dir: Path):
        """Create dataset.yaml file for YOLO training"""
        dataset_yaml = {
            'path': str(dataset_dir.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'names': {
                0: 'person',
                1: 'bicycle',
                2: 'car',
                3: 'motorcycle',
                4: 'bus',
                5: 'truck'
            }
        }
        
        yaml_path = dataset_dir / "dataset.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(dataset_yaml, f, default_flow_style=False)
        
        print(f"Created dataset config: {yaml_path}")
    
    def train(self, dataset_path: str = None, **kwargs):
        """
        Train YOLO model
        
        Args:
            dataset_path: Path to dataset.yaml file
            **kwargs: Additional training parameters
        """
        # Update config with kwargs
        self.config.update(kwargs)
        
        # Use default dataset if not provided
        if dataset_path is None:
            dataset_path = self.data_dir / "yolo_dataset" / "dataset.yaml"
        
        if not Path(dataset_path).exists():
            raise FileNotFoundError(f"Dataset config not found: {dataset_path}")
        
        print(f"Starting YOLO training with config:")
        for key, value in self.config.items():
            print(f"  {key}: {value}")
        
        # Initialize model
        model = YOLO(self.config['model'])
        
        # Start training
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        project_name = f"accident_detection_{timestamp}"
        
        results = model.train(
            data=str(dataset_path),
            epochs=self.config['epochs'],
            batch=self.config['batch_size'],
            imgsz=self.config['imgsz'],
            patience=self.config['patience'],
            save_period=self.config['save_period'],
            device=self.config['device'],
            project=str(self.output_dir),
            name=project_name,
            exist_ok=True
        )
        
        # Copy best model to models directory
        best_model = Path(results.save_dir) / "weights" / "best.pt"
        if best_model.exists():
            target_path = self.data_dir / "models" / "yolov8_custom.pt"
            shutil.copy2(best_model, target_path)
            print(f"Best model saved to: {target_path}")
        
        return results
    
    def validate(self, model_path: str):
        """Validate trained model"""
        model = YOLO(model_path)
        
        # Validate on validation set
        dataset_path = self.data_dir / "yolo_dataset" / "dataset.yaml"
        results = model.val(data=str(dataset_path))
        
        return results
    
    def export(self, model_path: str, format: str = "onnx"):
        """Export model to different formats"""
        model = YOLO(model_path)
        exported_path = model.export(format=format)
        print(f"Model exported to: {exported_path}")
        return exported_path

def main():
    parser = argparse.ArgumentParser(description="Train YOLO model for accident detection")
    parser.add_argument("--data", type=str, help="Path to dataset directory")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--img-size", type=int, default=640, help="Image size")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model")
    parser.add_argument("--device", type=str, default="auto", help="Device to use")
    parser.add_argument("--validate", action="store_true", help="Validate model after training")
    parser.add_argument("--export", action="store_true", help="Export model after training")
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = YOLOTrainer()
    
    try:
        # Prepare dataset if provided
        if args.data:
            print(f"Preparing dataset from: {args.data}")
            dataset_path = trainer.prepare_dataset(args.data)
            dataset_yaml = dataset_path / "dataset.yaml"
        else:
            dataset_yaml = None
        
        # Train model
        print("Starting training...")
        results = trainer.train(
            dataset_path=dataset_yaml,
            epochs=args.epochs,
            batch_size=args.batch_size,
            imgsz=args.img_size,
            model=args.model,
            device=args.device
        )
        
        # Validate if requested
        if args.validate:
            print("Validating model...")
            best_model = Path(results.save_dir) / "weights" / "best.pt"
            if best_model.exists():
                trainer.validate(str(best_model))
        
        # Export if requested
        if args.export:
            print("Exporting model...")
            best_model = Path(results.save_dir) / "weights" / "best.pt"
            if best_model.exists():
                trainer.export(str(best_model))
        
        print("Training completed successfully!")
        
    except Exception as e:
        print(f"Training failed: {e}")
        raise

if __name__ == "__main__":
    main()
