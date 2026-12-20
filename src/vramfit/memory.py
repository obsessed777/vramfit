from __future__ import annotations

from vramfit.models import (
    KV_QUANT_BYTES,
    OPTIMIZER_BYTES_PER_PARAM,
    QUANT_BYTES_PER_PARAM,
    VALID_MODES,
    EstimateReport,
    MemoryBreakdown,
    ModelSpec,
)

BYTES_PER_GIB = 1024**3

QUANT_ALIASES: dict[str, str] = {
    "4bit": "q4_k_m",
    "4b": "q4_k_m",
    "q4": "q4_k_m",
    "6bit": "q6_k",
    "6b": "q6_k",
    "q6": "q6_k",
    "8bit": "int8",
    "8b": "int8",
    "q8": "q8_0",
    "16bit": "fp16",
    "16b": "fp16",
    "half": "fp16",
    "32bit": "fp32",
    "32b": "fp32",
    "float32": "fp32",
    "float16": "fp16",
    "bfloat16": "bf16",
}

MODE_ALIASES: dict[str, str] = {
    "inf": "inference",
    "infer": "inference",
    "run": "inference",
    "chat": "inference",
    "train": "full",
    "ft": "full",
    "finetune": "full",
    "fine-tune": "full",
    "full-ft": "full",
}


def _validate_choice(
    name: str,
    value: str,
    allowed: dict[str, float],
    aliases: dict[str, str] | None = None,
) -> str:
    key = value.strip().lower()
    if aliases and key in aliases:
        key = aliases[key]
    if key not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(f"Unsupported {name} '{value}'. Allowed values: {choices}")
    return key


def calc_weights_gb(spec: ModelSpec, quant: str) -> float:
    """VRAM required to hold all model weights at the given quantization."""
    q = _validate_choice("quant", quant, QUANT_BYTES_PER_PARAM, QUANT_ALIASES)
    return (spec.total_params * QUANT_BYTES_PER_PARAM[q]) / BYTES_PER_GIB


def calc_lora_trainable_params(spec: ModelSpec, lora_rank: int = 16) -> int:
    """Analytical LoRA parameter count assuming all linear projections (Q,K,V,O + MLP) are adapted."""
    q_dim = spec.num_attention_heads * spec.head_dim
    kv_dim = spec.num_kv_heads * spec.head_dim
    attn_lora = lora_rank * (
        (spec.hidden_size + q_dim)       # Q
        + (spec.hidden_size + kv_dim)    # K
        + (spec.hidden_size + kv_dim)    # V
        + (q_dim + spec.hidden_size)     # O
    )
    mlp_matrices = 3 if spec.is_gated_mlp else 2
    mlp_lora = mlp_matrices * lora_rank * (spec.hidden_size + spec.intermediate_size)
    return spec.num_layers * (attn_lora + mlp_lora)


def calc_kv_cache_gb(
    spec: ModelSpec,
    *,
    ctx: int,
    batch_size: int = 1,
    kv_quant: str = "fp16",
) -> float:
    """VRAM required for Key + Value cache across all layers (GQA/MQA aware)."""
    kq = _validate_choice("kv_quant", kv_quant, KV_QUANT_BYTES)
    kv_bytes = (
        2  # K and V tensors
        * spec.num_layers
        * spec.num_kv_heads
        * spec.head_dim
        * ctx
        * batch_size
        * KV_QUANT_BYTES[kq]
    )
    return kv_bytes / BYTES_PER_GIB


def calc_inference_activations_gb(
    spec: ModelSpec,
    *,
    ctx: int,
    batch_size: int = 1,
) -> float:
    """Working buffer for inference activations (FlashAttention / chunked prefill)."""
    active_tokens = min(ctx, 2048) * batch_size
    hidden_buf = active_tokens * spec.hidden_size * 2  # fp16/bf16
    mlp_buf = active_tokens * spec.intermediate_size * 2
    logits_buf = batch_size * spec.vocab_size * 4  # fp32 logits
    return (hidden_buf + mlp_buf + logits_buf) / BYTES_PER_GIB


def calc_training_activations_gb(
    spec: ModelSpec,
    *,
    ctx: int,
    batch_size: int = 1,
    grad_checkpointing: bool = True,
) -> float:
    """Activation memory during training with or without gradient checkpointing."""
    tokens = batch_size * ctx
    # Per-layer saved activations (attention + SwiGLU MLP intermediates) in bf16/fp16
    per_layer_bytes = tokens * (10 * spec.hidden_size + 2 * spec.intermediate_size) * 2
    logits_bytes = tokens * spec.vocab_size * 4  # cross-entropy fp32 logits (often chunked, ~25%)
    logits_chunked = min(logits_bytes, batch_size * min(ctx, 1024) * spec.vocab_size * 4)

    if grad_checkpointing:
        # Only layer input checkpoints + 1 active recomputed layer at a time
        checkpoints_bytes = tokens * spec.hidden_size * spec.num_layers * 2
        total_bytes = checkpoints_bytes + per_layer_bytes + logits_chunked
    else:
        total_bytes = spec.num_layers * per_layer_bytes + logits_chunked

    return total_bytes / BYTES_PER_GIB


def calc_cuda_overhead_gb(weights_gb: float, *, training: bool = False) -> float:
    """Baseline CUDA context, kernels, and allocator fragmentation overhead."""
    base = 1.0 if training else 0.5
    frac = 0.08 if training else 0.05
    return base + frac * weights_gb


def estimate_memory(
    spec: ModelSpec,
    *,
    mode: str = "inference",
    quant: str | None = None,
    kv_quant: str | None = None,
    ctx: int = 4096,
    batch_size: int = 1,
    optimizer: str | None = None,
    lora_rank: int = 16,
    grad_checkpointing: bool | None = None,
) -> EstimateReport:
    """Estimate full VRAM breakdown for inference or training (full, lora, qlora)."""
    if ctx <= 0:
        raise ValueError("Context length (ctx) must be positive.")
    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    mode_norm = mode.strip().lower()
    mode_norm = MODE_ALIASES.get(mode_norm, mode_norm)
    if mode_norm not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Allowed: {', '.join(VALID_MODES)}")

    # Mode-appropriate defaults
    if mode_norm == "inference":
        inferred_quant = quant or spec.default_quant or "fp16"
        q = _validate_choice("quant", inferred_quant, QUANT_BYTES_PER_PARAM, QUANT_ALIASES)
        kq = _validate_choice("kv_quant", kv_quant or "fp16", KV_QUANT_BYTES, QUANT_ALIASES)
        weights_gb = calc_weights_gb(spec, q)
        kv_cache_gb = calc_kv_cache_gb(spec, ctx=ctx, batch_size=batch_size, kv_quant=kq)
        activations_gb = calc_inference_activations_gb(spec, ctx=ctx, batch_size=batch_size)
        overhead_gb = calc_cuda_overhead_gb(weights_gb, training=False)

        breakdown = MemoryBreakdown(
            weights_gb=weights_gb,
            kv_cache_gb=kv_cache_gb,
            activations_gb=activations_gb,
            overhead_gb=overhead_gb,
        )
        return EstimateReport(
            spec=spec,
            mode=mode_norm,
            quant=q,
            kv_quant=kq,
            ctx=ctx,
            batch_size=batch_size,
            memory=breakdown,
        )

    # Training modes: full, lora, qlora
    default_quant = "nf4" if mode_norm == "qlora" else "bf16"
    q = _validate_choice("quant", quant or default_quant, QUANT_BYTES_PER_PARAM, QUANT_ALIASES)
    default_opt = "paged_adamw_8bit" if mode_norm == "qlora" else "adamw"
    opt = _validate_choice("optimizer", optimizer or default_opt, OPTIMIZER_BYTES_PER_PARAM)
    use_ckpt = True if grad_checkpointing is None else grad_checkpointing

    weights_gb = calc_weights_gb(spec, q)

    if mode_norm == "full":
        trainable_params = spec.total_params
        lora_adapters_gb = 0.0
        used_lora_rank = None
    else:
        if lora_rank <= 0:
            raise ValueError("LoRA rank must be positive.")
        trainable_params = calc_lora_trainable_params(spec, lora_rank=lora_rank)
        lora_adapters_gb = (trainable_params * 2.0) / BYTES_PER_GIB  # bf16/fp16 adapters
        used_lora_rank = lora_rank

    grad_bytes_per_param = 4.0 if q == "fp32" else 2.0
    gradients_gb = (trainable_params * grad_bytes_per_param) / BYTES_PER_GIB
    optimizer_gb = (trainable_params * OPTIMIZER_BYTES_PER_PARAM[opt]) / BYTES_PER_GIB
    activations_gb = calc_training_activations_gb(
        spec,
        ctx=ctx,
        batch_size=batch_size,
        grad_checkpointing=use_ckpt,
    )
    overhead_gb = calc_cuda_overhead_gb(weights_gb, training=True)

    breakdown = MemoryBreakdown(
        weights_gb=weights_gb,
        lora_adapters_gb=lora_adapters_gb,
        kv_cache_gb=0.0,
        gradients_gb=gradients_gb,
        optimizer_gb=optimizer_gb,
        activations_gb=activations_gb,
        overhead_gb=overhead_gb,
    )

    return EstimateReport(
        spec=spec,
        mode=mode_norm,
        quant=q,
        kv_quant="none",
        ctx=ctx,
        batch_size=batch_size,
        memory=breakdown,
        optimizer=opt,
        lora_rank=used_lora_rank,
        grad_checkpointing=use_ckpt,
        trainable_params=trainable_params,
    )
