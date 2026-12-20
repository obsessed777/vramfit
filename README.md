# vramfit

[![CI](https://github.com/obsessed777/vramfit/actions/workflows/ci.yml/badge.svg)](https://github.com/obsessed777/vramfit/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Zero PyTorch](https://img.shields.io/badge/PyTorch-not%20required-orange.svg)](#why-vramfit)

**Will that LLM fit on your GPU — and how fast will it run or fine-tune?**  
`vramfit` estimates exact VRAM usage, decode speed (`tok/s`), training time (`QLoRA / LoRA / Full`), max `batch_size` / `context_len`, and recommends the best open-weight model for your GPU — **in 1 second, without downloading gigabytes of weights or installing PyTorch.**

![vramfit interactive btop-style TUI demo](assets/demo.gif)

---

## Why `vramfit`?

- **Zero PyTorch / CUDA dependencies** — pure Python (`typer` + `rich` + `textual`). Pulls only the ~2 KB `config.json` from Hugging Face (works on day zero for any new HF model or pasted URL, with local caching and AWQ/GPTQ/FP8 auto-detection).
- **Interactive `btop`-style TUI (`vramfit ui`)** — smooth RGB gradient VRAM bars, live search (`/`), 39-GPU picker modal (`g`), live Hugging Face URL loader (`h`), Inference / QLoRA / LoRA / Full toggle (`m`), dataset token budget (`t`), Russian keyboard layout support, and one-key native clipboard copy (`Enter`).
- **Smart GPU advisor (`vramfit pick`)** — auto-detects your GPU (`nvidia-smi` / Apple Silicon) and picks the **Sweet Spot**, **Max Quality**, and **Fastest** open-weight models across **33+ curated LLMs** (Qwen 3, Qwen 3 MoE 30B-A3B, Gemma 3, Llama 3, DeepSeek R1, Mistral, Phi-4) and **39 GPUs** (NVIDIA RTX 20–50, AMD RX 7000, Apple Silicon M1–M4, Datacenter T4/L4/A100/H100/H200/B200).
- **CLI + Python API + `--json`** — use it interactively in the terminal or import `estimate()` / `recommend()` in training scripts before hitting `CUDA Out of Memory`.

---

## Installation

```bash
# From GitHub (latest)
pip install git+https://github.com/obsessed777/vramfit.git

# Once published on PyPI
pip install vramfit-cli
```

---

## Quick Start

### 1. Launch the Interactive TUI (`vramfit ui`)

```bash
vramfit ui
# or start with any specific GPU
vramfit ui rtx 4090
```

| Key | Action |
|---|---|
| `↑` / `↓` | Navigate models & update live VRAM breakdown |
| `m` | Cycle mode: `INFERENCE` → `QLORA` → `LORA` → `FULL` |
| `q` | Cycle quantization (`auto`, `q4_k_m`, `q6_k`, `int8`, `bf16`) |
| `c` | Cycle context length (`4k`, `8k`, `16k`, `32k`) |
| `t` | Cycle training token budget (`1M`, `10M`, `100M`, `1B`) |
| `g` | Open searchable **39-GPU picker modal** |
| `h` | Paste **any Hugging Face URL / repo ID** into the live dashboard (persisted locally) |
| `/` | Filter models by name, family, or task |
| `Enter` | Copy ready-to-run command (`ollama run ...` / `vramfit ...`) to system clipboard |

### 2. Auto-pick the Best Model for Your GPU (`vramfit pick`)

```bash
# Auto-detect your local GPU and pick the sweet spot
vramfit pick

# Pass any GPU name (no quotes needed) and optional family / task
vramfit pick rtx 4060 ti 8gb --family qwen3
vramfit pick rtx 4090 --task coding
vramfit pick mac 36 --task reasoning
```

### 3. Check Any Hugging Face Model, URL, or Short Name

```bash
# Short catalog names work instantly offline (no `check` subcommand needed)
vramfit qwen3:8b -q 4bit --ctx 8192

# Paste any full Hugging Face URL — even models not in the built-in catalog
vramfit https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct --mode qlora --ctx 4096 --tokens 10M

# Auto-detects pre-quantized AWQ/GPTQ/FP8 repos without --quant
vramfit https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ --ctx 8192
```

![vramfit CLI output](assets/cli_demo.png)

### 4. Browse Built-in GPUs & Models

```bash
vramfit gpus
vramfit models
vramfit models --family qwen
```

### 5. Python API

```python
from vramfit import estimate, recommend

report = estimate(
    "Qwen/Qwen3-14B",
    mode="qlora",
    ctx=8192,
    gpu="rtx 4090",
    tokens=10_000_000,
)
print(f"Total VRAM: {report.total_gb:.2f} GB | Fits: {report.fits_gpu}")
print(f"Max batch: {report.fit_limits.max_batch_size} | Max ctx: {report.fit_limits.max_ctx:,}")

for pick in recommend("rtx 4060 ti 8gb"):
    print(pick.tier, pick.model.display_name, pick.quant, f"~{pick.est_tok_s:.0f} t/s")
```

---

## Architecture & Modules

```mermaid
flowchart LR
    User["CLI / TUI / Python API"] --> HF["hf_client.py<br/>HF URL + config.json + cache"]
    User --> Cat["catalog.py<br/>33+ curated + weekly HF models"]
    User --> GPU["gpus.py<br/>39 GPUs + nvidia-smi/sysctl"]

    HF --> Spec["models.py<br/>ModelSpec (GQA/MQA/MoE)"]
    Cat --> Spec

    Spec --> Mem["memory.py<br/>Weights, KV, LoRA/Opt, Act"]
    Spec --> Perf["perf.py<br/>Bandwidth tok/s & TFLOPS hours"]
    GPU --> Perf

    Mem --> Fit["solver.py<br/>Binary search max batch/ctx"]
    Mem --> Rec["recommender.py<br/>Sweet Spot / Quality / Fast"]
    Perf --> Rec
    GPU --> Fit

    Mem --> Out["render.py / tui.py<br/>Rich tables, JSON, btop TUI"]
    Perf --> Out
    Fit --> Out
    Rec --> Out
```

| Module | Responsibility |
|---|---|
| [`models.py`](src/vramfit/models.py) | Analytical transformer parameter counter (GQA/MQA, SwiGLU, tied embeddings, MoE active vs total) & typed report dataclasses |
| [`hf_client.py`](src/vramfit/hf_client.py) | Fetches `config.json` (~2 KB) from Hugging Face URLs/IDs, caches locally (`~/.cache/vramfit`), auto-detects AWQ/GPTQ/FP8, persists custom TUI models |
| [`memory.py`](src/vramfit/memory.py) | Exact VRAM formulas for `inference`, `qlora`, `lora`, and `full` (weights, KV-cache, LoRA adapters, gradients, AdamW/8-bit states, activations with/without grad checkpointing) |
| [`gpus.py`](src/vramfit/gpus.py) | 39 hardware profiles (NVIDIA, AMD, Apple Silicon, Datacenter), fuzzy natural-language lookup, and local GPU auto-detection (`nvidia-smi` / `sysctl`) |
| [`perf.py`](src/vramfit/perf.py) | Decode speed (`tok/s` from memory bandwidth) and training time (`hours` from FP16/BF16 TFLOPS × MFU) |
| [`solver.py`](src/vramfit/solver.py) | Binary search for maximum feasible `batch_size` and `context_len` on a target GPU |
| [`catalog.py`](src/vramfit/catalog.py) | Curated catalog of 33+ open-weight LLMs + loader for weekly GitHub-synced `trending_catalog.json` |
| [`recommender.py`](src/vramfit/recommender.py) | Multi-objective scorer picking **Sweet Spot**, **Max Quality**, and **Fastest** configs per GPU |
| [`render.py`](src/vramfit/render.py) | Compact Rich terminal tables (80-col safe) + `--json` output |
| [`tui.py`](src/vramfit/tui.py) | Interactive `btop`-style Textual dashboard with RGB gradients, GPU/HF modals, and native clipboard copy |
| [`cli.py`](src/vramfit/cli.py) | Typer CLI with shorthand `vramfit <model>`, unquoted GPU names, and interactive ambiguity prompt |

---

## Gated Models

For gated Hugging Face repos (e.g. Meta Llama 405B), export your token once:

```bash
export HF_TOKEN=hf_...
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
