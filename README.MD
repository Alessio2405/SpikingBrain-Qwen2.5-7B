# SpikingBrain on Qwen2.5-7B

Hybrid Transformer with adaptive spiking neurons and mixed attention (linear + sliding window).
Reference implementation based on the **SpikingBrain Technical Report (https://arxiv.org/abs/2509.05276)** and a converted Qwen2.5-7B backbone.

---

## Overview

**SpikingBrain-7B** is an experimental architecture combining:

* Adaptive-threshold spiking neurons for activation sparsity
* Hybrid attention strategy: **Linear Attention** (global, O(N)) + **Sliding-Window Attention** (local, causal)
* Rotary positional embeddings (RoPE)
* Architecture inspired by Qwen2.5-7B (converted attention + continual pretraining)

This repository contains a prototype model, spiking modules, two attention implementations, RoPE utilities, and a converter scaffold for Qwen → SpikingBrain conversion.

> ⚠️ Research prototype — many components are illustrative and require careful engineering and large-scale compute for production use.

---

## Key Features

* Alternating linear / sliding-window attention across transformer layers
* Adaptive spiking neuron module (`AdaptiveSpikingNeuron`) to encourage sparsity
* Spike encoder / decoder to simulate spiking during inference
* Rotary positional embeddings (RoPE) compatible with Qwen-style models
* `SpikingBrainConverter` scaffolding to initialize from Qwen2.5-7B weights
* Simple generation API (sampling / top-k)

---

## Requirements

* Python 3.8+
* PyTorch (use appropriate CUDA build for GPU)

Install minimal dependency:

```bash
pip install torch
```

---

## Quick Start

Run the included example:

```bash
python spikingbrain7b.py
```

Example usage inside Python:

```python
import torch
from spikingbrain7b import SpikingBrain7B  # adjust import path as needed

model = SpikingBrain7B(
    vocab_size=152064,
    hidden_size=3584,
    num_layers=32,
    num_heads=32,
    window_size=512,
    max_seq_len=131072,
)

# Random input
batch_size, seq_len = 2, 2048
input_ids = torch.randint(0, model.vocab_size, (batch_size, seq_len))

# Forward pass (standard)
logits = model(input_ids, use_spiking=False)
print(logits.shape)  # [2, 2048, vocab_size]

# Forward pass with simulated spiking
logits_spiking = model(input_ids, use_spiking=True)
print(logits_spiking.shape)

# Generation (sampling)
prompt = torch.randint(0, model.vocab_size, (1, 10))
generated = model.generate(prompt, max_new_tokens=50, temperature=0.8, top_k=50)
print(generated.shape)
```

---

## Summary

* `SpikingBrain7B(...)` — main model class. `forward(input_ids, use_spiking=False)` returns logits.
* `generate(input_ids, max_new_tokens, temperature, top_k)` — simple sampling loop (no KV caching).
* `HybridAttentionBlock` — alternates `LinearAttention` and `SlidingWindowAttention`.
* `LinearAttention` — feature-map based linear attention.
* `SlidingWindowAttention` — local causal attention with fixed window size.
* `AdaptiveSpikingNeuron`, `SpikeEncoder`, `SpikeDecoder` — spiking building blocks.
* `RotaryPositionalEmbedding` — RoPE utilities.

---

## Conversion & Training Notes

`SpikingBrainConverter` contains helper code to initialize attention modules from a Qwen2.5-7B checkpoint. Important notes:

* Weight copying is an **initialization** step — requires continual pretraining / fine-tuning to adapt to new attention types.
* The included `continual_pretrain` is illustrative. Real continual pretraining across hundreds of billions of tokens requires:

  * Distributed training infra (multi-GPU, multi-node)
  * Mixed precision, scheduler, optimizer tuning
  * Large-scale streaming/tokenized datasets and curriculum for sequence length scaling (8K → 16K → 32K → 64K → 128K)
* Long-context inference/training needs optimized attention kernels (FlashAttention, Triton) and KV caching / chunking to be practical.

---

## Limitations & TODO

* `SlidingWindowAttention._create_sliding_window_mask` is naive O(N²). Replace with streaming/optimized kernel for long sequences.
* `generate()` currently reruns full forward pass per token — add KV caching for efficiency.
* Validate numerical stability of `LinearAttention` vs softmax attention.
* Spiking modules are simulation-only; neuromorphic deployment requires hardware-specific adaptation.

---

## Example Training

This is a pseudo-command template — adapt to your infra and data pipeline:

```bash
python train.py \
  --model-config spikingbrain_config.json \
  --data /path/to/streaming/tokenized/dataset \
  --epochs 1 \
  --batch-size 8 \
  --seq-len 8192 \
  --lr 1e-4 \
  --precision fp16
```

> The repo does not include a full `train.py` or distributed-launch utilities by default.

---


## Credits etc.

* Inspired by the SpikingBrain technical report (arXiv:2509.05276) and Qwen2.5-7B architecture.
* Use this repository as a research starting point — contributions, improvements, and optimizations are welcome.
