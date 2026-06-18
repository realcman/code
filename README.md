# TASTE Model Implementation - Assignment 2

This repository contains the implementation of a simplified TASTE (Text-Aligned Speech Tokenization and Embedding) model for MDS5122/AIR5011 Assignment 2.

## Project Structure

```
.
├── Assignment2/
│   ├── example_code.py          # Main model implementation (completed)
│   ├── utt2text_and_feature.py  # Extract text and speech features
│   └── s3.sh                     # Original S3 token extraction script
├── preprocess_librispeech.py    # Preprocess LibriSpeech dataset
├── extract_s3.py                # Python version of S3 extraction
├── train.py                     # Training script with logging
├── evaluate.py                  # Evaluation script for accuracy
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Setup Instructions

### 1. Environment Setup

#### Create and activate conda environment:
```bash
conda create -n pyt39 python=3.9
conda activate pyt39
```

#### Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Download Required Models and Data

#### Download LibriSpeech dataset:
- Training: `train-clean-100.tar.gz` (100 hours)
- Testing: `test-clean.tar.gz` (5 hours)
- URL: https://www.openslr.org/12

Extract to a directory, e.g., `./data/LibriSpeech/`

#### Download CosyVoice model:
- ModelScope: https://www.modelscope.cn/studios/tic/CosyVoice-300M
- Or GitHub: https://github.com/FunAudioLLM/CosyVoice

Extract to a directory, e.g., `./models/CosyVoice-300M/`

#### Download Whisper model:
The script will automatically download `openai/whisper-large-v3` from HuggingFace.

## Usage

### Step 1: Preprocess LibriSpeech Dataset

Create jsonl files with audio-text pairs:

```bash
# For training data
python preprocess_librispeech.py \
    --librispeech_dir ./data/LibriSpeech/train-clean-100 \
    --output_jsonl ./data/train.jsonl \
    --max_samples 5000 \
    --verify_audio

# For test data
python preprocess_librispeech.py \
    --librispeech_dir ./data/LibriSpeech/test-clean \
    --output_jsonl ./data/test.jsonl \
    --verify_audio
```

For quick testing with a small subset:
```bash
python preprocess_librispeech.py \
    --librispeech_dir ./data/LibriSpeech/train-clean-100 \
    --output_jsonl ./data/train_small.jsonl \
    --max_samples 100
```

### Step 2: Extract Text and Speech Features

Extract text embeddings and Whisper features:

```bash
python Assignment2/utt2text_and_feature.py \
    --jsonl ./data/train.jsonl \
    --model_dir ./models/CosyVoice-300M \
    --output_text ./data/utt2text_emb.pt \
    --output_whisper ./data/utt2whisper.pt \
    --max_duration 30.0
```

### Step 3: Extract S3 Tokens

Extract S3 speech tokens using the ONNX model:

```bash
python extract_s3.py \
    --librispeech_dir ./data/LibriSpeech/train-clean-100 \
    --output_dir ./data/s3_tokens \
    --cosyvoice_dir ./models/CosyVoice \
    --onnx_path ./models/CosyVoice-300M/speech_tokenizer_v1.onnx
```

This will create `./data/s3_tokens/speech_token.pt` containing S3 tokens.

### Step 4: Update Paths in example_code.py

Edit `Assignment2/example_code.py` to set the correct paths:

```python
UTT2_S3_PATH = "./data/s3_tokens/speech_token.pt"
UTT2_TEXT_EMB_PATH = "./data/utt2text_emb.pt"
UTT2_WHISPER_PATH = "./data/utt2whisper.pt"
COSYVOICE_MODEL_DIR = "./models/CosyVoice-300M"
```

### Step 5: Train the Model

Train the model with default hyperparameters:

```bash
python train.py \
    --batch_size 8 \
    --num_epochs 10 \
    --lr 1e-4 \
    --weight_decay 1e-3 \
    --hidden_dim -1 \
    --freeze_llm \
    --checkpoint_dir ./checkpoints \
    --output_dir ./outputs
```

For faster training with smaller model:
```bash
python train.py \
    --batch_size 4 \
    --num_epochs 5 \
    --lr 5e-4 \
    --checkpoint_dir ./checkpoints \
    --output_dir ./outputs
```

Training will save:
- Checkpoints to `./checkpoints/`
- Training curves to `./outputs/training_curves.png`
- Loss history to `./outputs/loss_history.json`

### Step 6: Evaluate the Model

Compute top-1 S3 token prediction accuracy:

```bash
python evaluate.py \
    --checkpoint ./checkpoints/best_model.pt \
    --batch_size 8 \
    --output_dir ./outputs
```

With autoregressive evaluation (slower but more realistic):
```bash
python evaluate.py \
    --checkpoint ./checkpoints/best_model.pt \
    --batch_size 8 \
    --eval_autoregressive \
    --num_autoregressive_samples 100 \
    --output_dir ./outputs
```

Results will be saved to `./outputs/evaluation_results.json`

## Model Architecture

### SimpleTextSpeechAggregator
- Uses cross-attention mechanism to align speech features with text
- Query (Q): Text embeddings from CosyVoice
- Key (K): Final layer of Whisper encoder (speech features)
- Value (V): Middle layer of Whisper encoder (speech features)
- Output: Text-aligned speech embeddings

### CosyVoiceS3Model
- Integrates aggregator with CosyVoice LLM
- Fuses text embeddings with aligned speech embeddings
- Predicts S3 tokens autoregressively
- Uses teacher forcing during training

## Hyperparameters

Default hyperparameters (from `example_code.py`):

```python
S3_VOCAB_SIZE = 4096
BATCH_SIZE = 8
LR = 1e-4
WEIGHT_DECAY = 1e-3
NUM_EPOCHS = 10
GRAD_CLIP = 1.0
TRAIN_RATIO = 0.95
```

These can be adjusted via command-line arguments in `train.py`.

## Hardware Requirements

- **GPU**: Recommended with at least 12GB VRAM (e.g., RTX 3060 or better)
- **RAM**: At least 16GB system RAM
- **Storage**: ~20GB for data and models

For limited hardware:
- Reduce batch size (e.g., `--batch_size 2`)
- Use fewer training samples (e.g., `--max_samples 1000` in preprocessing)
- Use half-precision training (modify code to use `torch.cuda.amp`)

## Windows-Specific Notes

- All scripts are Python-based for cross-platform compatibility
- Use forward slashes or double backslashes in paths
- If you encounter issues with `s3.sh`, use `extract_s3.py` instead
- GPU acceleration requires CUDA-enabled PyTorch:
  ```bash
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
  ```

## Troubleshooting

### Issue: Out of memory
- Reduce batch size: `--batch_size 2`
- Reduce max audio duration: `--max_duration 20.0`
- Use fewer samples for testing

### Issue: CosyVoice model loading error
- Check that the model directory contains all required files
- Verify the path in `COSYVOICE_MODEL_DIR`
- Check for `huggingface_hub` compatibility (patch is included in code)

### Issue: Whisper download fails
- Check internet connection
- Manually download from HuggingFace and specify local path
- Use a different Whisper model size (e.g., `whisper-medium`)

## Expected Results

After training for 10 epochs on train-clean-100 (small subset):
- Training loss: ~3.0 - 5.0
- Validation loss: ~3.5 - 5.5
- Top-1 S3 accuracy: ~30% - 50% (depending on data size and hyperparameters)

These are rough estimates. Actual results depend on:
- Amount of training data
- Model hyperparameters
- Training duration
- Hardware used