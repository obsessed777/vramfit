from __future__ import annotations

from vramfit.models import (
    QUANT_BYTES_PER_PARAM,
    EstimateReport,
    GpuFitResult,
    GpuSpec,
    ModelSpec,
)

BYTES_PER_GIB = 1024**3


def estimate_inference_tok_s(
    spec: ModelSpec,
    gpu: GpuSpec,
    *,
    quant: str,
    kv_cache_gb: float,
    batch_size: int = 1,
) -> float:
    """Estimate decode throughput (tokens/sec) from GPU memory bandwidth.

    Autoregressive decode is memory-bandwidth bound: each token streams active weights
    plus the current KV-cache from VRAM.
    """
    bytes_per_param = QUANT_BYTES_PER_PARAM[quant]
    active_weights_gb = (spec.active_params * bytes_per_param) / BYTES_PER_GIB
    # For batch_size > 1, weights are amortized across the batch while KV-cache scales.
    bytes_per_step_gb = active_weights_gb + kv_cache_gb
    if bytes_per_step_gb <= 0:
        return 0.0

    efficiency = 0.65 if gpu.category == "apple" else 0.72
    effective_bw = gpu.bandwidth_gb_s * efficiency
    steps_per_sec = effective_bw / bytes_per_step_gb
    return steps_per_sec * batch_size


def estimate_training_tok_s(
    spec: ModelSpec,
    gpu: GpuSpec,
    *,
    mode: str,
    grad_checkpointing: bool = True,
) -> float:
    """Estimate training throughput (tokens/sec) from GPU FP16/BF16 TFLOPS and MFU."""
    # Approximate FLOPs per token:
    # - full: 6N (or 8N with gradient checkpointing recompute)
    # - lora / qlora: ~4.5N (or ~6N with gradient checkpointing)
    if mode == "full":
        flops_mult = 8.0 if grad_checkpointing else 6.0
        mfu = 0.35
    elif mode == "qlora":
        flops_mult = 6.0 if grad_checkpointing else 4.5
        mfu = 0.24  # NF4 dequantization overhead
    else:  # lora
        flops_mult = 6.0 if grad_checkpointing else 4.5
        mfu = 0.32

    if gpu.category == "apple":
        mfu *= 0.65

    flops_per_token = flops_mult * spec.active_params
    effective_flops = gpu.fp16_tflops * 1e12 * mfu
    return effective_flops / flops_per_token if flops_per_token > 0 else 0.0


def evaluate_gpu_fit(
    report: EstimateReport,
    gpu: GpuSpec,
    *,
    tokens: int | None = None,
) -> GpuFitResult:
    """Check whether an EstimateReport fits on a GPU and estimate its speed."""
    utilization = report.total_gb / gpu.usable_vram_gb if gpu.usable_vram_gb > 0 else 999.0
    if utilization > 1.0:
        status = "oom"
    elif utilization >= 0.85:
        status = "tight"
    else:
        status = "fits"

    if report.mode == "inference":
        tok_s = estimate_inference_tok_s(
            report.spec,
            gpu,
            quant=report.quant,
            kv_cache_gb=report.memory.kv_cache_gb,
            batch_size=report.batch_size,
        )
        train_hours = None
    else:
        tok_s = estimate_training_tok_s(
            report.spec,
            gpu,
            mode=report.mode,
            grad_checkpointing=report.grad_checkpointing,
        )
        train_hours = (tokens / tok_s / 3600.0) if (tokens and tok_s > 0) else None

    return GpuFitResult(
        gpu=gpu,
        utilization=utilization,
        status=status,
        est_tok_s=tok_s,
        train_hours=train_hours,
    )
