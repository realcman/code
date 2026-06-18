#!/usr/bin/env python3
import argparse
import json
import os

# Set Hugging Face mirror endpoint
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import torch
import torchaudio
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
# PATCH: Add CosyVoice to sys.path
import sys
import os
cosyvoice_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../models/CosyVoice")
sys.path.insert(0, cosyvoice_path)
# Add Matcha-TTS submodule to sys.path (required by CosyVoice)
# IMPORTANT: Insert at position 0 to avoid conflict with system matcha.py
matcha_path = os.path.join(cosyvoice_path, "third_party/Matcha-TTS")
sys.path.insert(0, matcha_path)

# Force import correct matcha package before CosyVoice imports it
# Remove any cached matcha module to avoid conflict with system matcha.py
if 'matcha' in sys.modules:
    del sys.modules['matcha']
# Also remove any submodules that might be cached
for key in list(sys.modules.keys()):
    if key.startswith('matcha.'):
        del sys.modules[key]

# Temporarily remove site-packages from sys.path to avoid importing wrong matcha.py
site_packages_paths = [p for p in sys.path if 'site-packages' in p]
for sp_path in site_packages_paths:
    sys.path.remove(sp_path)

# Now import matcha - it should find the correct package from matcha_path
import matcha
# Verify we got the right one by checking __file__ points to Matcha-TTS directory
matcha_file = getattr(matcha, '__file__', '')
if matcha_file and 'Matcha-TTS' not in matcha_file:
    # This means we imported the wrong matcha.py file from site-packages
    raise ImportError(f"Imported wrong matcha module: {matcha_file}. Expected matcha package from Matcha-TTS")

# Restore site-packages paths immediately after importing matcha
for sp_path in site_packages_paths:
    sys.path.append(sp_path)

from cosyvoice.cli.cosyvoice import CosyVoice

# --- huggingface_hub compatibility patch (for CosyVoice) ---
try:
    import huggingface_hub as _hfh
    if not hasattr(_hfh, "cached_download"):
        from huggingface_hub import hf_hub_download as _hf_hub_download

        def cached_download(*args, **kwargs):
            return _hf_hub_download(*args, **kwargs)

        _hfh.cached_download = cached_download
except Exception:
    pass


def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def load_audio(path, target_sr=16000):
    audio, sr = torchaudio.load(path)
    if sr != target_sr:
        audio = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)(audio)
    if audio.shape[0] > 1:
        audio = audio.mean(0, keepdim=True)
    return audio.squeeze(0), target_sr  # (T,), sr


def extract_whisper_encoder_feats(waveform, model, processor, device, max_duration=30.0):
    # waveform: 1D torch tensor at 16k
    num_seconds = waveform.numel() / 16000.0
    if num_seconds > max_duration:
        return None, None

    audio_np = waveform.numpy()
    inputs = processor(
        audio_np,
        sampling_rate=16000,
        return_tensors="pt",
    )
    input_features = inputs.input_features.to(device)

    with torch.no_grad():
        enc_out = model.model.encoder(
            input_features=input_features,
            output_hidden_states=True,
        )

    hidden_states = enc_out.hidden_states  # list: [layer0, layer1, ..., last]
    mid_idx = len(hidden_states) // 2
    mid_layer = hidden_states[mid_idx].cpu().squeeze(0)   # (T, D)
    final_layer = hidden_states[-1].cpu().squeeze(0)      # (T, D)
    return mid_layer, final_layer


def main(args):
    # load CosyVoice for text embedding
    cosy = CosyVoice(args.model_dir)
    emb_layer = cosy.model.llm.text_embedding

    # load Whisper encoder
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Use Hugging Face mirror for model download
    processor = AutoProcessor.from_pretrained(
        "openai/whisper-large-v3",
        mirror="hf-mirror.com"
    )
    whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
        "openai/whisper-large-v3",
        mirror="hf-mirror.com"
    ).to(device)
    whisper_model.eval()

    data = load_jsonl(args.jsonl)

    utt2text_emb = {}
    utt2whisper_mid = {}
    utt2whisper_final = {}

    print(f"Loaded {len(data)} items from {args.jsonl}")

    for item in tqdm(data):
        audio_path = item["audio_path"]
        text = item["text"]

        # ----- CosyVoice text embedding -----
        text_token, text_token_len = cosy.frontend._extract_text_token(text)  # [1, L], [1]
        with torch.no_grad():
            text_token = text_token.to(emb_layer.weight.device).long()
            text_emb = emb_layer(text_token)  # [1, L, D]
        utt2text_emb[audio_path] = text_emb.squeeze(0).cpu()  # [L, D]

        # ----- Whisper encoder features -----
        waveform, _ = load_audio(audio_path, target_sr=16000)
        mid_feat, final_feat = extract_whisper_encoder_feats(
            waveform, whisper_model, processor, device, max_duration=args.max_duration
        )
        utt2whisper_mid[audio_path] = mid_feat
        utt2whisper_final[audio_path] = final_feat

    # save outputs
    torch.save(utt2text_emb, args.output_text)
    print(f"Saved CosyVoice text embeddings for {len(utt2text_emb)} items to {args.output_text}")

    whisper_output = {
        "mid": utt2whisper_mid,
        "final": utt2whisper_final,
    }
    torch.save(whisper_output, args.output_whisper)
    print(f"Saved Whisper features for {len(utt2whisper_mid)} items to {args.output_whisper}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=str, required=True, help="Input jsonl with audio_path and text")
    parser.add_argument("--model_dir", type=str, required=True, help="CosyVoice1 model dir")
    parser.add_argument("--output_text", type=str, required=True, help="Output .pt for CosyVoice text embeddings")
    parser.add_argument("--output_whisper", type=str, required=True, help="Output .pt for Whisper features")
    parser.add_argument("--max_duration", type=float, default=30.0, help="Max audio length (seconds) to process")
    main(parser.parse_args())
