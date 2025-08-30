


#!/usr/bin/env python3
"""
LSTM Training Script for Accident Detection System
Trains an LSTM model for accident detection from motion sequences
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from datetime import datetime
import pickle

from models.lstm_detector import AccidentLSTM

class AccidentDataset(Dataset):
    """Dataset for accident detection training"""
    
    def __init__(self, sequences, labels, sequence_length=30):
        self.sequences = sequences
        self.labels = labels
        self.sequence_length = sequence_length
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        label = self.labels[idx]
        
        # Pad or truncate sequence to fixed length
        if len(sequence) < self.sequence_length:
            # Pad with zeros
            padding = np.zeros((self.sequence_length - len(sequence), sequence.shape[1]))
            sequence = np.vstack([sequence, padding])
        else:
            # Truncate to sequence_length
            sequence = sequence[-self.sequence_length:]
        
        return torch.FloatTensor(sequence), torch.LongTensor([label])

class LSTMTrainer:
    """LSTM model trainer for accident detection"""
    
    def __init__(self, data_dir: str = "data", output_dir: str = "training/outputs"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training configuration
        self.config = {
            'input_size': 64,
            'hidden_size': 128,
            'num_layers': 2,
            'dropout': 0.2,
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 100,
            'sequence_length': 30,
            'device': 'auto'
        }
        
        # Set device
        if self.config['device'] == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(self.config['device'])
        
        print(f"Using device: {self.device}")
    
    def prepare_dataset(self, data_path: str, test_size: float = 0.2, val_size: float = 0.2):
        """
        Prepare dataset for LSTM training
        
        Args:
            data_path: Path to dataset directory
            test_size: Fraction of data for testing
            val_size: Fraction of training data for validation
        """
        data_path = Path(data_path)
        
        if not data_path.exists():
            raise FileNotFoundError(f"Dataset path not found: {data_path}")
        
        # Load and process data
        sequences, labels = self._load_data(data_path)
        
        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            sequences, labels, test_size=test_size, random_state=42, stratify=labels
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=42, stratify=y_temp
        )
        
        print(f"Dataset split:")
        print(f"  Train: {len(X_train)} samples")
        print(f"  Validation: {len(X_val)} samples")
        print(f"  Test: {len(X_test)} samples")
        
        # Create datasets
        train_dataset = AccidentDataset(X_train, y_train, self.config['sequence_length'])
        val_dataset = AccidentDataset(X_val, y_val, self.config['sequence_length'])
        test_dataset = AccidentDataset(X_test, y_test, self.config['sequence_length'])
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config['batch_size'], 
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=self.config['batch_size'], 
            shuffle=False
        )
        test_loader = DataLoader(
            test_dataset, 
            batch_size=self.config['batch_size'], 
            shuffle=False
        )
        
        return train_loader, val_loader, test_loader
    
    def _load_data(self, data_path: Path):
        """Load and process data from directory"""
        sequences = []
        labels = []
        
        # Load normal sequences
        normal_path = data_path / "normal"
        if normal_path.exists():
            for file_path in normal_path.glob("*.npy"):
                sequence = np.load(file_path)
                sequences.append(sequence)
                labels.append(0)  # Normal
        
        # Load accident sequences
        accident_path = data_path / "accident"
        if accident_path.exists():
            for file_path in accident_path.glob("*.npy"):
                sequence = np.load(file_path)
                sequences.append(sequence)
                labels.append(1)  # Accident
        
        print(f"Loaded {len(sequences)} sequences:")
        print(f"  Normal: {labels.count(0)}")
        print(f"  Accident: {labels.count(1)}")
        
        return sequences, labels
    
    def train(self, train_loader, val_loader, **kwargs):
        """
        Train LSTM model
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            **kwargs: Additional training parameters
        """
        # Update config with kwargs
        self.config.update(kwargs)
        
        # Initialize model
        model = AccidentLSTM(
            input_size=self.config['input_size'],
            hidden_size=self.config['hidden_size'],
            num_layers=self.config['num_layers'],
            dropout=self.config['dropout']
        ).to(self.device)
        
        # Loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=self.config['learning_rate'])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        print(f"Starting LSTM training with config:")
        for key, value in self.config.items():
            print(f"  {key}: {value}")
        
        for epoch in range(self.config['epochs']):
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for sequences, labels in train_loader:
                sequences = sequences.to(self.device)
                labels = labels.squeeze().to(self.device)
                
                optimizer.zero_grad()
                outputs = model(sequences)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for sequences, labels in val_loader:
                    sequences = sequences.to(self.device)
                    labels = labels.squeeze().to(self.device)
                    
                    outputs = model(sequences)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            # Calculate metrics
            train_loss_avg = train_loss / len(train_loader)
            val_loss_avg = val_loss / len(val_loader)
            train_acc = 100 * train_correct / train_total
            val_acc = 100 * val_correct / val_total
            
            # Update history
            history['train_loss'].append(train_loss_avg)
            history['val_loss'].append(val_loss_avg)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)
            
            # Learning rate scheduling
            scheduler.step(val_loss_avg)
            
            # Early stopping
            if val_loss_avg < best_val_loss:
                best_val_loss = val_loss_avg
                patience_counter = 0
                # Save best model
                best_model_path = self.output_dir / "best_lstm_model.pth"
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'config': self.config,
                    'epoch': epoch,
                    'val_loss': val_loss_avg
                }, best_model_path)
            else:
                patience_counter += 1
            
            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{self.config['epochs']}]")
                print(f"  Train Loss: {train_loss_avg:.4f}, Train Acc: {train_acc:.2f}%")
                print(f"  Val Loss: {val_loss_avg:.4f}, Val Acc: {val_acc:.2f}%")
                print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            # Early stopping
            if patience_counter >= 20:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        # Save training history
        history_path = self.output_dir / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(history, f)
        
        # Plot training curves
        self._plot_training_curves(history)
        
        return model, history
    
    def _plot_training_curves(self, history):
        """Plot training curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss curves
        ax1.plot(history['train_loss'], label='Train Loss')
        ax1.plot(history['val_loss'], label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy curves
        ax2.plot(history['train_acc'], label='Train Accuracy')
        ax2.plot(history['val_acc'], label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "training_curves.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def evaluate(self, model, test_loader):
        """Evaluate model on test set"""
        model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for sequences, labels in test_loader:
                sequences = sequences.to(self.device)
                labels = labels.squeeze().to(self.device)
                
                outputs = model(sequences)
                _, predicted = torch.max(outputs.data, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        accuracy = 100 * sum(1 for p, l in zip(all_predictions, all_labels) if p == l) / len(all_labels)
        
        print(f"Test Accuracy: {accuracy:.2f}%")
        print("\nClassification Report:")
        print(classification_report(all_labels, all_predictions, target_names=['Normal', 'Accident']))
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        self._plot_confusion_matrix(cm)
        
        return accuracy, all_predictions, all_labels
    
    def _plot_confusion_matrix(self, cm):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.colorbar()
        
        classes = ['Normal', 'Accident']
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)
        
        # Add text annotations
        thresh = cm.max() / 2.
        for i, j in np.ndindex(cm.shape):
            plt.text(j, i, format(cm[i, j], 'd'),
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black")
        
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        plt.tight_layout()
        plt.savefig(self.output_dir / "confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def save_model(self, model, model_name: str = "accident_detector.pth"):
        """Save trained model"""
        model_path = self.data_dir / "models" / model_name
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': self.config,
            'input_size': self.config['input_size'],
            'hidden_size': self.config['hidden_size'],
            'num_layers': self.config['num_layers'],
            'dropout': self.config['dropout']
        }, model_path)
        
        print(f"Model saved to: {model_path}")
        return model_path

def main():
    parser = argparse.ArgumentParser(description="Train LSTM model for accident detection")
    parser.add_argument("--data", type=str, required=True, help="Path to dataset directory")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--hidden-size", type=int, default=128, help="Hidden size")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of LSTM layers")
    parser.add_argument("--sequence-length", type=int, default=30, help="Sequence length")
    parser.add_argument("--device", type=str, default="auto", help="Device to use")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate model after training")
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = LSTMTrainer()
    
    try:
        # Prepare dataset
        print(f"Preparing dataset from: {args.data}")
        train_loader, val_loader, test_loader = trainer.prepare_dataset(args.data)
        
        # Train model
        print("Starting LSTM training...")
        model, history = trainer.train(
            train_loader,
            val_loader,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            sequence_length=args.sequence_length,
            device=args.device
        )
        
        # Evaluate if requested
        if args.evaluate:
            print("Evaluating model...")
            trainer.evaluate(model, test_loader)
        
        # Save model
        trainer.save_model(model)
        
        print("LSTM training completed successfully!")
        
    except Exception as e:
        print(f"Training failed: {e}")
        raise

if __name__ == "__main__":
    main()
