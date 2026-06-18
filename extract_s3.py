#!/usr/bin/env python3
"""
Extract S3 tokens from audio files
This is a Python version of the s3.sh script for better cross-platform compatibility
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path


def extract_s3_tokens(librispeech_dir, output_dir, cosyvoice_dir, onnx_path):
    """
    Extract S3 tokens from LibriSpeech dataset

    Args:
        librispeech_dir: Path to LibriSpeech directory
        output_dir: Output directory for S3 tokens
        cosyvoice_dir: Path to CosyVoice directory
        onnx_path: Path to speech_tokenizer_v1.onnx
    """
    librispeech_dir = Path(librispeech_dir)
    output_dir = Path(output_dir)
    cosyvoice_dir = Path(cosyvoice_dir)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all audio files
    print(f"Searching for audio files in {librispeech_dir}")
    audio_files = []

    for ext in ["*.flac", "*.wav"]:
        audio_files.extend(librispeech_dir.rglob(ext))

    print(f"Found {len(audio_files)} audio files")

    # Create wav.scp file
    # Use full path as key to match utt2text_emb and utt2whisper format
    wav_scp_path = output_dir / "wav.scp"
    with open(wav_scp_path, 'w') as f:
        for audio_file in sorted(audio_files):
            # Use full path as key to match other feature files
            audio_path_str = str(audio_file)
            # Create ID from relative path for wav.scp format
            rel_path = audio_file.relative_to(librispeech_dir)
            file_id = str(rel_path.with_suffix('')).replace('\\', '-').replace('/', '-')
            f.write(f"{file_id} {audio_path_str}\n")

    print(f"Created wav.scp with {len(audio_files)} entries")

    # Run extraction script
    # Try extract_speech_token_mp.py first, fallback to extract_speech_token.py
    extract_script_mp = cosyvoice_dir / "tools" / "extract_speech_token_mp.py"
    extract_script = cosyvoice_dir / "tools" / "extract_speech_token.py"
    
    if extract_script_mp.exists():
        extract_script = extract_script_mp
    elif not extract_script.exists():
        print(f"Error: Extract script not found at {extract_script}")
        print("Please check your CosyVoice installation")
        return False

    print(f"Running extraction script: {extract_script}")
    cmd = [
        sys.executable,
        str(extract_script),
        "--dir", str(output_dir),
        "--onnx_path", str(onnx_path),
    ]

    # Add CosyVoice dir to PYTHONPATH for the subprocess
    env = os.environ.copy()
    cosyvoice_path_str = str(cosyvoice_dir)
    matcha_path = str(cosyvoice_dir / "third_party" / "Matcha-TTS")
    env["PYTHONPATH"] = os.pathsep.join([cosyvoice_path_str, matcha_path, env.get("PYTHONPATH", "")])

    try:
        subprocess.run(cmd, check=True, env=env)
        
        # Convert output format if needed
        # extract_speech_token.py outputs utt2speech_token.pt
        # We need to convert list values to tensors and rename to speech_token.pt
        utt2speech_token_path = output_dir / "utt2speech_token.pt"
        speech_token_path = output_dir / "speech_token.pt"
        
        if utt2speech_token_path.exists():
            import torch
            utt2speech_token = torch.load(utt2speech_token_path, map_location="cpu")
            
            # Load wav.scp to map IDs back to full paths
            id2path = {}
            with open(wav_scp_path, 'r') as f:
                for line in f:
                    parts = line.strip().split(' ', 1)
                    if len(parts) == 2:
                        file_id, audio_path = parts
                        id2path[file_id] = audio_path
            
            # Convert list values to tensors and remap keys to full paths
            utt2s3 = {}
            for file_id, tokens in utt2speech_token.items():
                # Map file_id back to full audio path
                audio_path = id2path.get(file_id, file_id)
                if isinstance(tokens, list):
                    utt2s3[audio_path] = torch.tensor(tokens, dtype=torch.long)
                else:
                    utt2s3[audio_path] = tokens
            torch.save(utt2s3, speech_token_path)
            print(f"Converted and saved S3 tokens to {speech_token_path}")
            print(f"Total S3 token entries: {len(utt2s3)}")
        
        print("S3 token extraction completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running extraction script: {e}")
        return False
    except Exception as e:
        print(f"Error processing output: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Extract S3 tokens from audio files")
    parser.add_argument("--librispeech_dir", type=str, required=True,
                        help="Path to LibriSpeech directory")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for S3 tokens")
    parser.add_argument("--cosyvoice_dir", type=str, required=True,
                        help="Path to CosyVoice repository")
    parser.add_argument("--onnx_path", type=str, required=True,
                        help="Path to speech_tokenizer_v1.onnx")

    args = parser.parse_args()

    success = extract_s3_tokens(
        args.librispeech_dir,
        args.output_dir,
        args.cosyvoice_dir,
        args.onnx_path,
    )

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
