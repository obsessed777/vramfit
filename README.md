# vramfit

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Zero PyTorch](https://img.shields.io/badge/PyTorch-not%20required-orange.svg)](#why-vramfit)

**Will that LLM fit on your GPU?**  
`vramfit` estimates exact VRAM usage, GPU compatibility, decode/training speed, max batch/context limits, and auto-picks the best open-weight model for your hardware — **in 1 second, without downloading gigabytes of weights or installing PyTorch.**

![vramfit terminal demo](assets/demo.jpg)

## Why `vramfit`?

- **Zero heavy dependencies** — pure Python (`typer` + `rich`), pulls only the ~2 KB `config.json` from Hugging Face (and caches it locally).
- **Accurate transformer math** — accounts for GQA/MQA KV-cache, SwiGLU vs standard MLP, tied embeddings, MoE active vs total parameters, LoRA/QLoRA adapters, AdamW / 8-bit AdamW states, and gradient checkpointing.
- **Smart GPU advisor (`vramfit pick`)** — tell it your GPU (and optionally a model family or task), and it instantly picks the **Sweet Spot**, **Max Quality**, and **Fastest** open-weight models with optimal quantization and context length.
- **CLI + Python API + `--json`** — use it in your terminal or import it in training scripts before hitting `CUDA Out of Memory`.

## Installation

```bash
pip install git+https://github.com/obsessed777/vramfit.git
```

Or install locally for development:

```bash
git clone https://github.com/obsessed777/vramfit.git
cd vramfit
pip install -e .
```

## Quick Start

### 1. Check any Hugging Face model (Inference / QLoRA / LoRA / Full)

```bash
# Inference with 4-bit quantization
vramfit check meta-llama/Llama-3.1-8B-Instruct --quant q4_k_m --ctx 8192 --gpu rtx3060

# QLoRA fine-tuning with training time estimate for 10M tokens
vramfit check meta-llama/Llama-3.1-8B-Instruct --mode qlora --ctx 8192 --gpu rtx4090 --tokens 10M

# Works with local config.json files too (offline)
vramfit check ./config.json --mode lora --gpu a100
```

### 2. Auto-pick the best model for your GPU (`vramfit pick`)

```bash
# Auto-detect your local GPU (via nvidia-smi / Apple Silicon) and pick the sweet spot
vramfit pick

# Or pass any GPU name (no quotes needed) and optional family / task
vramfit pick rtx 4060 ti 8gb --family qwen
vramfit pick rtx 4090 --task coding
vramfit pick mac 36 --task reasoning
```

### 3. List built-in GPUs & Models

```bash
vramfit gpus
vramfit models
vramfit models --family qwen
```

### 4. Python API

```python
from vramfit import estimate, recommend

report = estimate(
    "Qwen/Qwen2.5-14B-Instruct",
    mode="qlora",
    ctx=8192,
    gpu="rtx4090",
    tokens=10_000_000,
)
print(f"Total VRAM: {report.total_gb:.2f} GB | Fits: {report.fits_gpu}")
print(f"Max batch: {report.fit_limits.max_batch_size} | Max ctx: {report.fit_limits.max_ctx}")

picks = recommend("rtx3060", family="qwen")
for p in picks:
    print(p.tier, p.model.display_name, p.quant, f"ctx={p.recommended_ctx}", f"~{p.est_tok_s:.0f} tok/s")
```

## Gated Models

For gated Hugging Face repos (like Meta Llama), export your token once:

```bash
export HF_TOKEN=hf_...
```

## License

MIT
