#!/usr/bin/env python3
"""
Quick start script for testing the implementation on a small dataset
This is useful for debugging and quick validation before full training
"""

import subprocess
import sys
from pathlib import Path


def run_command(cmd, description):
    """Run a command and print its output"""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}\n")

    result = subprocess.run(cmd, capture_output=False, text=True)

    if result.returncode != 0:
        print(f"\nError: Command failed with return code {result.returncode}")
        return False

    return True


def main():
    print("TASTE Model - Quick Start Script")
    print("="*60)

    # Check if we're in the right directory
    if not Path("Assignment2/example_code.py").exists():
        print("Error: Please run this script from the project root directory")
        sys.exit(1)

    # Configuration for quick testing
    librispeech_dir = "./data/LibriSpeech/train-clean-100"
    cosyvoice_dir = "./models/CosyVoice-300M"

    # Check if required directories exist
    if not Path(librispeech_dir).exists():
        print(f"\nWarning: LibriSpeech directory not found at {librispeech_dir}")
        print("Please download LibriSpeech dataset first")
        print("See README.md for instructions")
        sys.exit(1)

    if not Path(cosyvoice_dir).exists():
        print(f"\nWarning: CosyVoice model directory not found at {cosyvoice_dir}")
        print("Please download CosyVoice model first")
        print("See README.md for instructions")
        sys.exit(1)

    # Step 1: Preprocess (small subset for testing)
    if not run_command([
        sys.executable, "preprocess_librispeech.py",
        "--librispeech_dir", librispeech_dir,
        "--output_jsonl", "./data/train_small.jsonl",
        "--max_samples", "50",  # Only 50 samples for quick testing
    ], "Step 1: Preprocessing LibriSpeech (50 samples)"):
        return

    # Step 2: Extract features
    if not run_command([
        sys.executable, "Assignment2/utt2text_and_feature.py",
        "--jsonl", "./data/train_small.jsonl",
        "--model_dir", cosyvoice_dir,
        "--output_text", "./data/utt2text_emb_small.pt",
        "--output_whisper", "./data/utt2whisper_small.pt",
        "--max_duration", "30.0",
    ], "Step 2: Extracting text and speech features"):
        return

    # Step 3: Extract S3 tokens
    print("\n" + "="*60)
    print("Step 3: Extracting S3 tokens")
    print("="*60)
    print("Note: This step requires CosyVoice tools to be properly installed")
    print("If this fails, you may need to run the extraction manually")
    print("See README.md for details\n")

    if Path("./models/CosyVoice/tools/extract_speech_token_mp.py").exists():
        run_command([
            sys.executable, "extract_s3.py",
            "--librispeech_dir", librispeech_dir,
            "--output_dir", "./data/s3_tokens_small",
            "--cosyvoice_dir", "./models/CosyVoice",
            "--onnx_path", f"{cosyvoice_dir}/speech_tokenizer_v1.onnx",
        ], "Extracting S3 tokens")
    else:
        print("Skipping S3 extraction - CosyVoice tools not found")
        print("Please extract S3 tokens manually")

    # Print next steps
    print("\n" + "="*60)
    print("Quick Start Complete!")
    print("="*60)
    print("\nData preparation is done. Next steps:")
    print("\n1. Update paths in Assignment2/example_code.py:")
    print("   UTT2_S3_PATH = './data/s3_tokens_small/speech_token.pt'")
    print("   UTT2_TEXT_EMB_PATH = './data/utt2text_emb_small.pt'")
    print("   UTT2_WHISPER_PATH = './data/utt2whisper_small.pt'")
    print(f"   COSYVOICE_MODEL_DIR = '{cosyvoice_dir}'")
    print("\n2. Run training:")
    print("   python train.py --batch_size 2 --num_epochs 2 --freeze_llm")
    print("\n3. Run evaluation:")
    print("   python evaluate.py --checkpoint ./checkpoints/best_model.pt")
    print("\nFor full training, repeat the above steps with more data")
    print("See README.md for detailed instructions")


if __name__ == "__main__":
    main()
