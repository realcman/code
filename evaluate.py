#!/usr/bin/env python3
"""
Evaluation script for computing top-1 S3 token prediction accuracy
"""

import argparse
import json
from pathlib import Path
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Import from example_code
import sys
sys.path.insert(0, str(Path(__file__).parent / "Assignment2"))

from example_code import (
    CosyVoiceS3Model,
    S3Dataset,
    collate_fn,
    load_samples,
    load_cosyvoice_llm,
    predict_s3,
    S3_VOCAB_SIZE,
    S3_PAD_ID,
    IGNORE_ID,
)


def compute_top1_accuracy(model, dataloader, device):
    """
    Compute top-1 accuracy for S3 token prediction
    """
    model.eval()
    total_correct = 0
    total_tokens = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move tensors to device
            text_emb = batch["text_emb"].to(device)
            speech_last = batch["speech_last"].to(device)
            speech_mid = batch["speech_mid"].to(device)
            speech_mask = batch["speech_mask"].to(device)
            text_mask = batch["text_mask"].to(device)
            s3_targets = batch["s3_targets"].to(device)

            # Forward pass
            loss, logits, _ = model(
                text_emb=text_emb,
                speech_last=speech_last,
                speech_mid=speech_mid,
                speech_mask=speech_mask,
                text_mask=text_mask,
                s3_targets=s3_targets,
            )

            B = text_emb.size(0)
            text_lens = text_mask.sum(dim=1).cpu().numpy()
            s3_lens = (s3_targets != S3_PAD_ID).sum(dim=1).cpu().numpy()

            # For each sample in batch, compute accuracy
            for i in range(B):
                prefix_len = 2 + int(text_lens[i])  # [SOS] + text + [TASK]
                slen = int(s3_lens[i])

                if slen <= 1:
                    continue

                # Extract predicted logits for S3 tokens
                # Positions: prefix_len to prefix_len + slen - 1
                pred_logits = logits[i, prefix_len:prefix_len + slen - 1, :]  # (slen-1, V+1)
                target_tokens = s3_targets[i, :slen - 1]  # (slen-1,)

                # Get predictions
                pred_tokens = torch.argmax(pred_logits, dim=-1)  # (slen-1,)

                # Count correct predictions
                correct = (pred_tokens == target_tokens).sum().item()
                total_correct += correct
                total_tokens += len(target_tokens)

    accuracy = total_correct / total_tokens if total_tokens > 0 else 0.0
    return accuracy


def evaluate_autoregressive(model, samples, device, num_samples=100):
    """
    Evaluate using autoregressive generation and compute accuracy
    """
    model.eval()
    total_correct = 0
    total_tokens = 0

    random.shuffle(samples)
    eval_samples = samples[:num_samples]

    print(f"Evaluating {len(eval_samples)} samples autoregressively...")

    for sample in tqdm(eval_samples):
        text_emb = sample["text_emb"]
        speech_last = sample["speech_last"]
        speech_mid = sample["speech_mid"]
        s3_target = sample["s3_tokens"]

        if not torch.is_tensor(s3_target):
            s3_target = torch.tensor(s3_target, dtype=torch.long)

        # Generate S3 tokens
        pred_s3 = predict_s3(model, text_emb, speech_last, speech_mid, device)

        # Compute accuracy
        min_len = min(len(pred_s3), len(s3_target))
        if min_len > 0:
            correct = (pred_s3[:min_len] == s3_target[:min_len]).sum().item()
            total_correct += correct
            total_tokens += min_len

    accuracy = total_correct / total_tokens if total_tokens > 0 else 0.0
    return accuracy


def main(args):
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load samples
    print("Loading samples...")
    samples = load_samples()
    print(f"Loaded {len(samples)} samples")

    # Split into train and test
    random.shuffle(samples)
    n_train = int(len(samples) * args.train_ratio)
    test_samples = samples[n_train:]

    print(f"Test samples: {len(test_samples)}")

    # Create test dataset and dataloader
    test_ds = S3Dataset(test_samples)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # Get dimensions from example
    example = test_samples[0]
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
        freeze_llm=True,
    ).to(device)

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Compute teacher-forcing accuracy
    print("\n" + "="*60)
    print("Computing teacher-forcing top-1 accuracy...")
    print("="*60)
    teacher_forcing_acc = compute_top1_accuracy(model, test_loader, device)
    print(f"Teacher-forcing top-1 accuracy: {teacher_forcing_acc:.4f} ({teacher_forcing_acc*100:.2f}%)")

    # Compute autoregressive accuracy (optional, slower)
    if args.eval_autoregressive:
        print("\n" + "="*60)
        print("Computing autoregressive accuracy...")
        print("="*60)
        autoregressive_acc = evaluate_autoregressive(
            model,
            test_samples,
            device,
            num_samples=args.num_autoregressive_samples
        )
        print(f"Autoregressive accuracy: {autoregressive_acc:.4f} ({autoregressive_acc*100:.2f}%)")
    else:
        autoregressive_acc = None

    # Save results
    results = {
        'teacher_forcing_accuracy': float(teacher_forcing_acc),
        'autoregressive_accuracy': float(autoregressive_acc) if autoregressive_acc is not None else None,
        'num_test_samples': len(test_samples),
        'checkpoint': str(args.checkpoint),
    }

    output_path = Path(args.output_dir) / 'evaluation_results.json'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved evaluation results to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate TASTE model")

    # Data arguments
    parser.add_argument("--train_ratio", type=float, default=0.95,
                        help="Ratio of training data (to split test set)")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for evaluation")

    # Model arguments
    parser.add_argument("--hidden_dim", type=int, default=-1,
                        help="Hidden dimension for aggregator (-1 to use text_dim)")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")

    # Evaluation arguments
    parser.add_argument("--eval_autoregressive", action="store_true",
                        help="Also evaluate with autoregressive generation (slower)")
    parser.add_argument("--num_autoregressive_samples", type=int, default=100,
                        help="Number of samples for autoregressive evaluation")

    # Output arguments
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Directory for outputs")

    args = parser.parse_args()
    main(args)
