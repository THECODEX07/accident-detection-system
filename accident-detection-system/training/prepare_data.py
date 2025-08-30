#!/usr/bin/env python3
"""
Data Preparation Script for Accident Detection System
Prepares datasets for training YOLO and LSTM models
"""

import os
import cv2
import numpy as np
import json
import shutil
from pathlib import Path
import argparse
from datetime import datetime
import random
from tqdm import tqdm

class DataPreparator:
    """Data preparation utilities for accident detection training"""
    
    def __init__(self, output_dir: str = "data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def prepare_yolo_dataset(self, source_dir: str, output_name: str = "yolo_dataset"):
        """
        Prepare YOLO dataset from video files
        
        Args:
            source_dir: Directory containing video files
            output_name: Name for output dataset
        """
        source_dir = Path(source_dir)
        output_path = self.output_dir / output_name
        
        if not source_dir.exists():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")
        
        print(f"Preparing YOLO dataset from: {source_dir}")
        print(f"Output directory: {output_path}")
        
        # Create directory structure
        train_dir = output_path / "train"
        val_dir = output_path / "val"
        
        for dir_path in [train_dir, val_dir]:
            (dir_path / "images").mkdir(parents=True, exist_ok=True)
            (dir_path / "labels").mkdir(parents=True, exist_ok=True)
        
        # Process videos
        video_files = list(source_dir.glob("*.mp4")) + list(source_dir.glob("*.avi"))
        
        if not video_files:
            print("No video files found. Looking for image directories...")
            self._process_image_directories(source_dir, train_dir, val_dir)
        else:
            print(f"Found {len(video_files)} video files")
            self._process_videos(video_files, train_dir, val_dir)
        
        # Create dataset.yaml
        self._create_yolo_dataset_yaml(output_path)
        
        print(f"YOLO dataset prepared at: {output_path}")
        return output_path
    
    def _process_videos(self, video_files, train_dir, val_dir):
        """Process video files to extract frames"""
        for video_file in tqdm(video_files, desc="Processing videos"):
            cap = cv2.VideoCapture(str(video_file))
            
            frame_count = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Extract every 30th frame (1 frame per second for 30fps video)
                if frame_count % 30 == 0:
                    # Determine train/val split
                    if random.random() < 0.8:  # 80% train, 20% val
                        target_dir = train_dir
                    else:
                        target_dir = val_dir
                    
                    # Save frame
                    frame_name = f"{video_file.stem}_frame_{frame_count:06d}.jpg"
                    frame_path = target_dir / "images" / frame_name
                    cv2.imwrite(str(frame_path), frame)
                    
                    # Create dummy label file (you'll need to annotate these)
                    label_path = target_dir / "labels" / f"{video_file.stem}_frame_{frame_count:06d}.txt"
                    self._create_dummy_label(label_path)
                
                frame_count += 1
            
            cap.release()
    
    def _process_image_directories(self, source_dir, train_dir, val_dir):
        """Process image directories"""
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(source_dir.glob(f"**/*{ext}"))
            image_files.extend(source_dir.glob(f"**/*{ext.upper()}"))
        
        print(f"Found {len(image_files)} image files")
        
        for img_file in tqdm(image_files, desc="Processing images"):
            # Determine train/val split
            if random.random() < 0.8:  # 80% train, 20% val
                target_dir = train_dir
            else:
                target_dir = val_dir
            
            # Copy image
            target_path = target_dir / "images" / img_file.name
            shutil.copy2(img_file, target_path)
            
            # Create dummy label file
            label_path = target_dir / "labels" / f"{img_file.stem}.txt"
            self._create_dummy_label(label_path)
    
    def _create_dummy_label(self, label_path):
        """Create a dummy label file (you'll need to annotate these)"""
        # This creates a dummy label file with a car detection
        # In practice, you'll need to annotate your images using tools like LabelImg
        dummy_label = "2 0.5 0.5 0.2 0.2"  # class_id x_center y_center width height
        with open(label_path, 'w') as f:
            f.write(dummy_label)
    
    def _create_yolo_dataset_yaml(self, dataset_path):
        """Create dataset.yaml file for YOLO training"""
        dataset_yaml = {
            'path': str(dataset_path.absolute()),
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
        
        yaml_path = dataset_path / "dataset.yaml"
        with open(yaml_path, 'w') as f:
            import yaml
            yaml.dump(dataset_yaml, f, default_flow_style=False)
        
        print(f"Created dataset config: {yaml_path}")
    
    def prepare_lstm_dataset(self, source_dir: str, output_name: str = "lstm_dataset"):
        """
        Prepare LSTM dataset from video files
        
        Args:
            source_dir: Directory containing video files
            output_name: Name for output dataset
        """
        source_dir = Path(source_dir)
        output_path = self.output_dir / output_name
        
        if not source_dir.exists():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")
        
        print(f"Preparing LSTM dataset from: {source_dir}")
        print(f"Output directory: {output_path}")
        
        # Create directory structure
        normal_dir = output_path / "normal"
        accident_dir = output_path / "accident"
        
        normal_dir.mkdir(parents=True, exist_ok=True)
        accident_dir.mkdir(parents=True, exist_ok=True)
        
        # Process videos
        video_files = list(source_dir.glob("*.mp4")) + list(source_dir.glob("*.avi"))
        
        if not video_files:
            print("No video files found. Looking for sequence directories...")
            self._process_sequence_directories(source_dir, normal_dir, accident_dir)
        else:
            print(f"Found {len(video_files)} video files")
            self._process_videos_for_lstm(video_files, normal_dir, accident_dir)
        
        print(f"LSTM dataset prepared at: {output_path}")
        return output_path
    
    def _process_videos_for_lstm(self, video_files, normal_dir, accident_dir):
        """Process video files to extract feature sequences for LSTM"""
        for video_file in tqdm(video_files, desc="Processing videos for LSTM"):
            # Determine if this is an accident or normal video
            # You'll need to organize your videos into accident/normal folders
            # or use a naming convention
            is_accident = "accident" in video_file.name.lower()
            target_dir = accident_dir if is_accident else normal_dir
            
            # Extract feature sequences
            sequences = self._extract_feature_sequences(video_file)
            
            # Save sequences
            for i, sequence in enumerate(sequences):
                sequence_name = f"{video_file.stem}_seq_{i:04d}.npy"
                sequence_path = target_dir / sequence_name
                np.save(sequence_path, sequence)
    
    def _process_sequence_directories(self, source_dir, normal_dir, accident_dir):
        """Process pre-existing sequence directories"""
        # Look for normal and accident directories
        normal_source = source_dir / "normal"
        accident_source = source_dir / "accident"
        
        if normal_source.exists():
            print(f"Processing normal sequences from: {normal_source}")
            for file_path in normal_source.glob("*.npy"):
                shutil.copy2(file_path, normal_dir / file_path.name)
        
        if accident_source.exists():
            print(f"Processing accident sequences from: {accident_source}")
            for file_path in accident_source.glob("*.npy"):
                shutil.copy2(file_path, accident_dir / file_path.name)
    
    def _extract_feature_sequences(self, video_file, sequence_length=30, overlap=15):
        """
        Extract feature sequences from video
        
        Args:
            video_file: Path to video file
            sequence_length: Length of each sequence
            overlap: Overlap between sequences
        """
        cap = cv2.VideoCapture(str(video_file))
        
        sequences = []
        frame_features = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract features from frame (simplified version)
            features = self._extract_frame_features(frame)
            frame_features.append(features)
            
            # Create sequences
            if len(frame_features) >= sequence_length:
                sequence = np.array(frame_features[-sequence_length:])
                sequences.append(sequence)
                
                # Remove frames for overlap
                frame_features = frame_features[sequence_length - overlap:]
        
        cap.release()
        return sequences
    
    def _extract_frame_features(self, frame):
        """Extract features from a single frame"""
        # This is a simplified feature extraction
        # In practice, you might use more sophisticated features
        
        # Resize frame
        frame_resized = cv2.resize(frame, (64, 64))
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
        
        # Extract basic features (you can enhance this)
        features = []
        
        # Histogram features
        hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
        features.extend(hist.flatten())
        
        # Edge density
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features.append(edge_density)
        
        # Motion blur estimation (simplified)
        blur = cv2.Laplacian(gray, cv2.CV_64F).var()
        features.append(blur)
        
        # Pad to 64 features
        while len(features) < 64:
            features.append(0.0)
        
        return np.array(features[:64])
    
    def create_sample_dataset(self):
        """Create a sample dataset for testing"""
        print("Creating sample dataset for testing...")
        
        # Create sample YOLO dataset
        yolo_sample = self.output_dir / "yolo_sample"
        train_dir = yolo_sample / "train"
        val_dir = yolo_sample / "val"
        
        for dir_path in [train_dir, val_dir]:
            (dir_path / "images").mkdir(parents=True, exist_ok=True)
            (dir_path / "labels").mkdir(parents=True, exist_ok=True)
        
        # Create sample images and labels
        for i in range(100):
            # Create a simple image
            img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            
            # Save to train or val
            if i < 80:
                target_dir = train_dir
            else:
                target_dir = val_dir
            
            img_path = target_dir / "images" / f"sample_{i:04d}.jpg"
            cv2.imwrite(str(img_path), img)
            
            # Create sample label
            label_path = target_dir / "labels" / f"sample_{i:04d}.txt"
            with open(label_path, 'w') as f:
                f.write("2 0.5 0.5 0.3 0.3")  # car in center
        
        # Create dataset.yaml
        self._create_yolo_dataset_yaml(yolo_sample)
        
        # Create sample LSTM dataset
        lstm_sample = self.output_dir / "lstm_sample"
        normal_dir = lstm_sample / "normal"
        accident_dir = lstm_sample / "accident"
        
        normal_dir.mkdir(parents=True, exist_ok=True)
        accident_dir.mkdir(parents=True, exist_ok=True)
        
        # Create sample sequences
        for i in range(50):
            # Normal sequence
            normal_seq = np.random.randn(30, 64)
            np.save(normal_dir / f"normal_{i:04d}.npy", normal_seq)
            
            # Accident sequence
            accident_seq = np.random.randn(30, 64)
            np.save(accident_dir / f"accident_{i:04d}.npy", accident_seq)
        
        print(f"Sample datasets created:")
        print(f"  YOLO: {yolo_sample}")
        print(f"  LSTM: {lstm_sample}")
        
        return yolo_sample, lstm_sample
    
    def create_annotation_guide(self):
        """Create an annotation guide for users"""
        guide_content = """# Data Annotation Guide for Accident Detection System

## YOLO Object Detection Annotation

### Required Classes:
- 0: person
- 1: bicycle  
- 2: car
- 3: motorcycle
- 4: bus
- 5: truck

### Annotation Format:
Each image should have a corresponding .txt file with YOLO format:
```
class_id x_center y_center width height
```

### Annotation Tools:
1. **LabelImg**: https://github.com/tzutalin/labelImg
2. **CVAT**: https://cvat.org/
3. **Roboflow**: https://roboflow.com/

### Steps:
1. Install LabelImg: `pip install labelImg`
2. Run: `labelImg`
3. Set format to YOLO
4. Annotate your images
5. Save annotations in labels/ directory

## LSTM Sequence Annotation

### Data Organization:
```
lstm_dataset/
├── normal/
│   ├── normal_0001.npy
│   ├── normal_0002.npy
│   └── ...
└── accident/
    ├── accident_0001.npy
    ├── accident_0002.npy
    └── ...
```

### Feature Extraction:
Each .npy file should contain a sequence of 64-dimensional feature vectors.
Sequence length: 30 frames (configurable)

### Creating Sequences:
1. Extract frames from videos
2. Extract features from each frame
3. Group into sequences of 30 frames
4. Label as normal or accident
5. Save as .npy files

## Tips for Better Training:

### YOLO:
- Use diverse images (different lighting, weather, angles)
- Include edge cases and difficult scenarios
- Balance classes (don't have too many of one class)
- Use data augmentation

### LSTM:
- Include various accident types
- Use different traffic scenarios
- Include false positive cases
- Balance normal vs accident sequences

## Recommended Dataset Sizes:

### YOLO:
- Minimum: 1,000 images per class
- Recommended: 5,000+ images per class
- Total: 30,000+ images

### LSTM:
- Minimum: 500 sequences per class
- Recommended: 2,000+ sequences per class
- Total: 4,000+ sequences
"""
        
        guide_path = self.output_dir / "annotation_guide.md"
        with open(guide_path, 'w') as f:
            f.write(guide_content)
        
        print(f"Annotation guide created: {guide_path}")

def main():
    parser = argparse.ArgumentParser(description="Prepare datasets for accident detection training")
    parser.add_argument("--source", type=str, help="Source directory with videos/images")
    parser.add_argument("--type", choices=["yolo", "lstm", "both"], default="both", 
                       help="Type of dataset to prepare")
    parser.add_argument("--output", type=str, default="data", help="Output directory")
    parser.add_argument("--sample", action="store_true", help="Create sample dataset")
    parser.add_argument("--guide", action="store_true", help="Create annotation guide")
    
    args = parser.parse_args()
    
    preparator = DataPreparator(args.output)
    
    if args.sample:
        preparator.create_sample_dataset()
    
    if args.guide:
        preparator.create_annotation_guide()
    
    if args.source:
        if args.type in ["yolo", "both"]:
            preparator.prepare_yolo_dataset(args.source)
        
        if args.type in ["lstm", "both"]:
            preparator.prepare_lstm_dataset(args.source)
    
    if not args.source and not args.sample and not args.guide:
        print("No action specified. Use --help for options.")
        print("Recommended: --sample to create sample datasets")

if __name__ == "__main__":
    main()
