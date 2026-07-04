import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging

from utils.seed import set_seed
from utils.device import get_device
from configs import model_config, training_config
from datasets.loaders import create_data_loader
from models.fusion.transformer_fusion import load_multimodal_model
from training.trainer import Trainer
from training.callbacks import EarlyStopping, ModelCheckpoint

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Train Multimodal Deepfake Detection System")
    parser.add_argument('--train_videos', nargs='+', required=True, help="List of paths to training videos")
    parser.add_argument('--train_labels', nargs='+', type=int, required=True, help="List of binary labels for training videos")
    parser.add_argument('--val_videos', nargs='+', help="List of validation videos")
    parser.add_argument('--val_labels', nargs='+', type=int, help="List of validation labels")
    parser.add_argument('--epochs', type=int, default=training_config.EPOCHS, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=training_config.BATCH_SIZE, help="Batch size")
    parser.add_argument('--lr', type=float, default=training_config.LEARNING_RATE, help="Learning rate")
    parser.add_argument('--output_dir', type=str, default='models/checkpoints', help="Checkpoint save directory")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Reproducibility
    set_seed(training_config.SEED)
    
    # 2. Device placement
    device = get_device()
    logger.info(f"Using training device: {device}")
    
    # 3. Create Datasets and DataLoaders
    logger.info("Initializing DataLoaders...")
    train_loader = create_data_loader(
        args.train_videos, args.train_labels, batch_size=args.batch_size, shuffle=True
    )
    
    val_loader = None
    if args.val_videos and args.val_labels:
        val_loader = create_data_loader(
            args.val_videos, args.val_labels, batch_size=args.batch_size, shuffle=False
        )
        
    # 4. Initialize model
    logger.info("Initializing model...")
    # Load default model structure (can use pretrained weights if paths provided)
    model = load_multimodal_model(
        visual_model_path=None, 
        audio_model_path=None, 
        device=str(device)
    )
    
    # 5. Define loss and optimizer
    # Use cross entropy for classification logits
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=training_config.WEIGHT_DECAY
    )
    
    trainer = Trainer(model, optimizer, criterion, device)
    
    # 6. Callbacks
    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.output_dir, 'best_checkpoint.pth')
    checkpoint = ModelCheckpoint(filepath=checkpoint_path, monitor='val_loss')
    early_stopping = EarlyStopping(patience=training_config.EARLY_STOPPING_PATIENCE)
    
    # 7. Training loop
    logger.info("Starting training loop...")
    for epoch in range(args.epochs):
        train_loss = trainer.train_epoch(train_loader)
        logger.info(f"Epoch {epoch+1}/{args.epochs} - Train Loss: {train_loss:.4f}")
        
        if val_loader:
            val_metrics = trainer.validate(val_loader)
            logger.info(f"Validation Metrics: {val_metrics}")
            
            # Save checkpoint if best
            checkpoint(val_metrics['loss'], model, epoch)
            
            # Check early stopping
            if early_stopping(val_metrics['loss']):
                logger.info("Early stopping triggered. Training stopped.")
                break
        else:
            # If no validation set, save every epoch checkpoint
            epoch_checkpoint = os.path.join(args.output_dir, f'epoch_{epoch}_checkpoint.pth')
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict()}, epoch_checkpoint)
            
    logger.info("Training completed successfully!")

if __name__ == '__main__':
    main()
