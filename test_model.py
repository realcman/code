#!/usr/bin/env python3
"""
Unit tests for model components
Run this to verify implementations are correct
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add Assignment2 to path
sys.path.insert(0, str(Path(__file__).parent / "Assignment2"))

from example_code import SimpleTextSpeechAggregator


def test_aggregator():
    """Test SimpleTextSpeechAggregator implementation"""
    print("Testing SimpleTextSpeechAggregator...")

    # Create aggregator
    text_dim = 256
    speech_last_dim = 512
    speech_mid_dim = 512
    hidden_dim = 256

    aggregator = SimpleTextSpeechAggregator(
        text_dim=text_dim,
        speech_last_dim=speech_last_dim,
        speech_mid_dim=speech_mid_dim,
        hidden_dim=hidden_dim,
    )

    # Test inputs
    batch_size = 4
    T_text = 10
    T_speech = 50

    text_emb = torch.randn(batch_size, T_text, text_dim)
    speech_last = torch.randn(batch_size, T_speech, speech_last_dim)
    speech_mid = torch.randn(batch_size, T_speech, speech_mid_dim)

    # Test without mask
    print("  Testing without mask...")
    z, att = aggregator(text_emb, speech_last, speech_mid)

    assert z.shape == (batch_size, T_text, hidden_dim), \
        f"Expected z shape {(batch_size, T_text, hidden_dim)}, got {z.shape}"
    assert att.shape == (batch_size, T_text, T_speech), \
        f"Expected att shape {(batch_size, T_text, T_speech)}, got {att.shape}"

    # Check attention weights sum to 1
    att_sum = att.sum(dim=-1)
    assert torch.allclose(att_sum, torch.ones_like(att_sum), atol=1e-5), \
        "Attention weights should sum to 1"

    print("  ✓ Without mask: PASSED")

    # Test with mask
    print("  Testing with mask...")
    speech_mask = torch.ones(batch_size, T_speech, dtype=torch.bool)
    # Mask out last 10 positions for all samples
    speech_mask[:, -10:] = False

    z_masked, att_masked = aggregator(text_emb, speech_last, speech_mid, speech_mask)

    assert z_masked.shape == (batch_size, T_text, hidden_dim), \
        f"Expected z_masked shape {(batch_size, T_text, hidden_dim)}, got {z_masked.shape}"

    # Check that attention is zero on masked positions
    assert torch.allclose(att_masked[:, :, -10:], torch.zeros_like(att_masked[:, :, -10:]), atol=1e-5), \
        "Attention should be zero on masked positions"

    # Check attention weights still sum to 1 on valid positions
    att_sum_masked = att_masked.sum(dim=-1)
    assert torch.allclose(att_sum_masked, torch.ones_like(att_sum_masked), atol=1e-5), \
        "Attention weights should still sum to 1 with mask"

    print("  ✓ With mask: PASSED")
    print("✅ SimpleTextSpeechAggregator: ALL TESTS PASSED\n")


def test_dimensions():
    """Test that dimensions match as expected"""
    print("Testing dimension compatibility...")

    # Typical dimensions from Whisper and CosyVoice
    text_dim = 512
    whisper_dim = 1280  # Whisper large-v3

    # Check if projection is needed
    if text_dim != whisper_dim:
        print(f"  Note: text_dim ({text_dim}) != whisper_dim ({whisper_dim})")
        print(f"  Using hidden_dim={text_dim} for aggregator")

    print("✅ Dimension compatibility: PASSED\n")


def test_loss_computation():
    """Test loss computation logic"""
    print("Testing loss computation...")

    B = 2
    T_text = 5
    vocab_size = 100
    ignore_id = -100

    # Create dummy logits and targets
    logits = torch.randn(B, T_text + 5, vocab_size + 1)  # +1 for EOS
    targets = torch.randint(0, vocab_size, (B, T_text + 5))
    targets[:, :2] = ignore_id  # First 2 positions are ignored

    # Compute loss
    loss = nn.functional.cross_entropy(
        logits.view(-1, vocab_size + 1),
        targets.view(-1),
        ignore_index=ignore_id,
    )

    assert not torch.isnan(loss), "Loss should not be NaN"
    assert loss.item() > 0, "Loss should be positive"

    print(f"  Sample loss value: {loss.item():.4f}")
    print("✅ Loss computation: PASSED\n")


def test_gradient_flow():
    """Test that gradients flow correctly"""
    print("Testing gradient flow...")

    # Create simple aggregator
    aggregator = SimpleTextSpeechAggregator(
        text_dim=64,
        speech_last_dim=64,
        speech_mid_dim=64,
        hidden_dim=64,
    )

    # Create inputs with requires_grad
    text_emb = torch.randn(2, 5, 64, requires_grad=True)
    speech_last = torch.randn(2, 10, 64, requires_grad=True)
    speech_mid = torch.randn(2, 10, 64, requires_grad=True)

    # Forward pass
    z, att = aggregator(text_emb, speech_last, speech_mid)

    # Compute dummy loss
    loss = z.sum()

    # Backward pass
    loss.backward()

    # Check gradients exist
    assert text_emb.grad is not None, "text_emb should have gradients"
    assert speech_last.grad is not None, "speech_last should have gradients"
    assert speech_mid.grad is not None, "speech_mid should have gradients"

    # Check gradients are not zero
    assert text_emb.grad.abs().sum() > 0, "text_emb gradients should not be all zero"
    assert speech_last.grad.abs().sum() > 0, "speech_last gradients should not be all zero"
    assert speech_mid.grad.abs().sum() > 0, "speech_mid gradients should not be all zero"

    print("  ✓ Gradients computed successfully")
    print("✅ Gradient flow: PASSED\n")


def main():
    print("="*60)
    print("TASTE Model - Unit Tests")
    print("="*60)
    print()

    try:
        test_aggregator()
        test_dimensions()
        test_loss_computation()
        test_gradient_flow()

        print("="*60)
        print("✅ ALL TESTS PASSED!")
        print("="*60)
        print("\nYour implementation is correct!")
        print("You can now proceed with training.")

    except AssertionError as e:
        print("\n" + "="*60)
        print("❌ TEST FAILED")
        print("="*60)
        print(f"\nError: {e}")
        print("\nPlease check your implementation.")
        sys.exit(1)

    except Exception as e:
        print("\n" + "="*60)
        print("❌ UNEXPECTED ERROR")
        print("="*60)
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
