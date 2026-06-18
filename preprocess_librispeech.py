#!/usr/bin/env python3
"""
Data preprocessing script for LibriSpeech dataset.
This script:
1. Parses LibriSpeech directory structure
2. Resamples audio to 16kHz
3. Creates jsonl file with audio_path and text pairs
"""

import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm
import torchaudio


def find_trans_files(librispeech_dir):
    """Find all .trans.txt files in LibriSpeech directory"""
    trans_files = []
    for root, dirs, files in os.walk(librispeech_dir):
        for f in files:
            if f.endswith('.trans.txt'):
                trans_files.append(os.path.join(root, f))
    return trans_files


def parse_trans_file(trans_file):
    """Parse a .trans.txt file and return dict mapping file_id to text"""
    trans_dict = {}
    with open(trans_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(' ', 1)
            if len(parts) == 2:
                file_id, text = parts
                trans_dict[file_id] = text
    return trans_dict


def resample_audio(audio_path, target_sr=16000):
    """Load and resample audio to target sample rate"""
    try:
        waveform, sr = torchaudio.load(audio_path)

        # Resample if necessary
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
            waveform = resampler(waveform)

        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = waveform.mean(0, keepdim=True)

        return waveform, target_sr
    except Exception as e:
        print(f"Error loading {audio_path}: {e}")
        return None, None


def main(args):
    librispeech_dir = Path(args.librispeech_dir)
    output_jsonl = Path(args.output_jsonl)

    # Create output directory if it doesn't exist
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    print(f"Searching for transcription files in {librispeech_dir}")
    trans_files = find_trans_files(librispeech_dir)
    print(f"Found {len(trans_files)} transcription files")

    # Collect all audio-text pairs
    pairs = []

    for trans_file in tqdm(trans_files, desc="Processing transcription files"):
        trans_dict = parse_trans_file(trans_file)
        trans_dir = os.path.dirname(trans_file)

        # Find corresponding audio files
        for file_id, text in trans_dict.items():
            # Try both .flac and .wav extensions
            audio_path = None
            for ext in ['.flac', '.wav']:
                candidate = os.path.join(trans_dir, f"{file_id}{ext}")
                if os.path.exists(candidate):
                    audio_path = candidate
                    break

            if audio_path is None:
                print(f"Warning: Audio file not found for {file_id}")
                continue

            # Verify audio can be loaded (optional check)
            if args.verify_audio:
                waveform, sr = resample_audio(audio_path, args.target_sr)
                if waveform is None:
                    continue

                # Check duration
                duration = waveform.shape[1] / sr
                if duration > args.max_duration or duration < args.min_duration:
                    continue

            pairs.append({
                'audio_path': audio_path,
                'text': text,
                'file_id': file_id
            })

    # Optionally limit the number of samples
    if args.max_samples > 0:
        pairs = pairs[:args.max_samples]

    print(f"Collected {len(pairs)} audio-text pairs")

    # Write to jsonl
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for pair in pairs:
            f.write(json.dumps(pair) + '\n')

    print(f"Saved to {output_jsonl}")

    # Print statistics
    if pairs:
        print("\nDataset statistics:")
        print(f"  Total samples: {len(pairs)}")
        print(f"  Sample text length (first 5):")
        for i, pair in enumerate(pairs[:5]):
            print(f"    {i+1}. {pair['text'][:80]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess LibriSpeech dataset")
    parser.add_argument("--librispeech_dir", type=str, required=True,
                        help="Path to LibriSpeech directory (e.g., train-clean-100)")
    parser.add_argument("--output_jsonl", type=str, required=True,
                        help="Output jsonl file path")
    parser.add_argument("--target_sr", type=int, default=16000,
                        help="Target sample rate (default: 16000)")
    parser.add_argument("--max_samples", type=int, default=-1,
                        help="Maximum number of samples to process (-1 for all)")
    parser.add_argument("--verify_audio", action="store_true",
                        help="Verify audio files can be loaded")
    parser.add_argument("--max_duration", type=float, default=30.0,
                        help="Maximum audio duration in seconds")
    parser.add_argument("--min_duration", type=float, default=0.5,
                        help="Minimum audio duration in seconds")

    args = parser.parse_args()
    main(args)
