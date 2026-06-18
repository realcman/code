#!/usr/bin/env python3
"""
Training script with logging, checkpointing, and visualization
"""

import argparse
import json
import os
import random
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# Import from example_code
import sys
sys.path.insert(0, str(Path(__file__).parent / "Assignment2"))

from example_code import (
    CosyVoiceS3Model,
    S3Dataset,
    collate_fn,
    load_samples,
    load_cosyvoice_llm,
    train_one_epoch,
    eval_one_epoch,
    S3_VOCAB_SIZE,
    S3_PAD_ID,
    IGNORE_ID,
)


def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, optimizer, epoch, train_loss, valid_loss, checkpoint_dir, is_best=False):
    """Save model checkpoint"""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'valid_loss': valid_loss,
    }

    # Save regular checkpoint
    checkpoint_path = checkpoint_dir / f'checkpoint_epoch_{epoch:03d}.pt'
    torch.save(checkpoint, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")

    # Save best checkpoint
    if is_best:
        best_path = checkpoint_dir / 'best_model.pt'
        torch.save(checkpoint, best_path)
        print(f"Saved best model to {best_path}")


def load_checkpoint(checkpoint_path, model, optimizer=None):
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return checkpoint.get('epoch', 0)


def plot_training_curves(train_losses, valid_losses, output_dir):
    """Plot and save training curves"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)

    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, valid_losses, 'r-', label='Validation Loss', linewidth=2)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss per Token', fontsize=12)
    plt.title('Training and Validation Loss', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    # Save figure
    plot_path = output_dir / 'training_curves.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved training curves to {plot_path}")

    plt.close()


def main(args):
    # Set random seed
    set_seed(args.seed)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load samples
    print("Loading samples...")
    samples = load_samples()
    print(f"Loaded {len(samples)} samples")

    # Split into train and validation
    random.shuffle(samples)
    n_train = int(len(samples) * args.train_ratio)
    train_samples = samples[:n_train]
    valid_samples = samples[n_train:]

    print(f"Train samples: {len(train_samples)}")
    print(f"Valid samples: {len(valid_samples)}")

    # Create datasets and dataloaders
    train_ds = S3Dataset(train_samples)
    valid_ds = S3Dataset(valid_samples)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
    )

    # Get dimensions from example
    example = train_samples[0]
    text_dim = example["text_emb"].size(-1)
    d_last = example["speech_last"].size(-1)
    d_mid = example["speech_mid"].size(-1)

    print(f"Text embedding dim: {text_dim}")
    print(f"Speech last layer dim: {d_last}")
    print(f"Speech mid layer dim: {d_mid}")

    # Load CosyVoice LLM
    print("Loading CosyVoice LLM...")
    llm = load_cosyvoice_llm(device)

    # Create model
    print("Creating model...")
    model = CosyVoiceS3Model(
        llm=llm,
        text_dim=text_dim,
        speech_last_dim=d_last,
        speech_mid_dim=d_mid,
        hidden_dim=args.hidden_dim if args.hidden_dim > 0 else text_dim,
        s3_vocab_size=S3_VOCAB_SIZE,
        s3_pad_id=S3_PAD_ID,
        freeze_llm=args.freeze_llm,
    ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Create optimizer
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
    )

    # Load checkpoint if specified
    start_epoch = 1
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        start_epoch = load_checkpoint(args.resume, model, optimizer) + 1

    # Training loop
    train_losses = []
    valid_losses = []
    best_valid_loss = float('inf')

    print(f"\nStarting training for {args.num_epochs} epochs...")
    for epoch in range(start_epoch, args.num_epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.num_epochs}")
        print(f"{'='*60}")

        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        train_losses.append(train_loss)

        # Validate
        valid_loss = eval_one_epoch(model, valid_loader, device)
        valid_losses.append(valid_loss)

        print(f"Train loss/token: {train_loss:.4f}")
        print(f"Valid loss/token: {valid_loss:.4f}")

        # Save checkpoint
        is_best = valid_loss < best_valid_loss
        if is_best:
            best_valid_loss = valid_loss
            print(f"New best validation loss: {best_valid_loss:.4f}")

        # Only save best if save_best_only is set; otherwise save on interval and best
        if (not args.save_best_only and epoch % args.save_interval == 0) or is_best:
            save_checkpoint(
                model,
                optimizer,
                epoch,
                train_loss,
                valid_loss,
                args.checkpoint_dir,
                is_best=is_best
            )

        # Save training curves
        if epoch % args.plot_interval == 0:
            plot_training_curves(train_losses, valid_losses, args.output_dir)

    # Final save (skip if only saving best)
    if not args.save_best_only:
        save_checkpoint(
            model,
            optimizer,
            args.num_epochs,
            train_losses[-1],
            valid_losses[-1],
            args.checkpoint_dir,
        )

    # Plot final training curves
    plot_training_curves(train_losses, valid_losses, args.output_dir)

    # Save loss history
    loss_history = {
        'train_losses': train_losses,
        'valid_losses': valid_losses,
    }
    loss_path = Path(args.output_dir) / 'loss_history.json'
    with open(loss_path, 'w') as f:
        json.dump(loss_history, f, indent=2)
    print(f"\nSaved loss history to {loss_path}")

    print("\nTraining complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TASTE model")

    # Data arguments
    parser.add_argument("--train_ratio", type=float, default=0.95,
                        help="Ratio of training data")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="Number of dataloader workers")

    # Model arguments
    parser.add_argument("--hidden_dim", type=int, default=-1,
                        help="Hidden dimension for aggregator (-1 to use text_dim)")
    parser.add_argument("--freeze_llm", action="store_true",
                        help="Freeze LLM parameters")

    # Training arguments
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--num_epochs", type=int, default=10,
                        help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-3,
                        help="Weight decay")
    parser.add_argument("--beta1", type=float, default=0.9,
                        help="Adam beta1")
    parser.add_argument("--beta2", type=float, default=0.999,
                        help="Adam beta2")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    # Checkpoint arguments
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                        help="Directory to save checkpoints")
    parser.add_argument("--save_interval", type=int, default=1,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint")

    # Output arguments
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Directory for outputs (plots, logs)")
    parser.add_argument("--plot_interval", type=int, default=1,
                        help="Plot training curves every N epochs")
    parser.add_argument("--save_best_only", action="store_true",
                        help="Only save best_model.pt (skip regular checkpoints)")

    args = parser.parse_args()
    main(args)
