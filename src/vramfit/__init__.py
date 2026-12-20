from __future__ import annotations

from dataclasses import replace

from vramfit.catalog import find_catalog_model
from vramfit.gpus import GPU_CATALOG, detect_local_gpu, get_comparison_gpus, resolve_gpu
from vramfit.hf_client import ModelConfigError, load_model_spec, normalize_hf_model_id
from vramfit.memory import estimate_memory
from vramfit.models import (
    EstimateReport,
    FitLimits,
    GpuFitResult,
    GpuSpec,
    MemoryBreakdown,
    ModelRecommendation,
    ModelSpec,
)
from vramfit.perf import evaluate_gpu_fit
from vramfit.recommender import recommend_models
from vramfit.solver import solve_fit_limits

__version__ = "0.2.0"
__all__ = [
    "EstimateReport",
    "FitLimits",
    "GPU_CATALOG",
    "GpuFitResult",
    "GpuSpec",
    "MemoryBreakdown",
    "ModelConfigError",
    "ModelRecommendation",
    "ModelSpec",
    "detect_local_gpu",
    "estimate",
    "load_model_spec",
    "recommend",
    "resolve_gpu",
]


def estimate(
    model: str | ModelSpec,
    *,
    mode: str = "inference",
    quant: str | None = None,
    kv_quant: str | None = None,
    ctx: int = 4096,
    batch_size: int = 1,
    optimizer: str | None = None,
    lora_rank: int = 16,
    grad_checkpointing: bool | None = None,
    gpu: str | GpuSpec | None = None,
    tokens: int | None = None,
    use_cache: bool = True,
    hf_token: str | None = None,
) -> EstimateReport:
    """Estimate VRAM, GPU compatibility, throughput, and fit limits for an LLM."""
    if isinstance(model, ModelSpec):
        spec = model
    else:
        normalized = normalize_hf_model_id(model)
        catalog_hit = find_catalog_model(normalized)
        spec = (
            catalog_hit.spec
            if catalog_hit is not None
            else load_model_spec(normalized, use_cache=use_cache, hf_token=hf_token)
        )
    target_gpu = (
        gpu
        if isinstance(gpu, GpuSpec) or gpu is None
        else resolve_gpu(gpu)
    )

    base_report = estimate_memory(
        spec,
        mode=mode,
        quant=quant,
        kv_quant=kv_quant,
        ctx=ctx,
        batch_size=batch_size,
        optimizer=optimizer,
        lora_rank=lora_rank,
        grad_checkpointing=grad_checkpointing,
    )

    comparison_gpus = get_comparison_gpus(target_gpu)
    gpu_fits = tuple(
        evaluate_gpu_fit(base_report, g, tokens=tokens)
        for g in comparison_gpus
    )
    fit_limits = solve_fit_limits(base_report, target_gpu) if target_gpu is not None else None

    return replace(
        base_report,
        tokens=tokens,
        target_gpu=target_gpu,
        gpu_fits=gpu_fits,
        fit_limits=fit_limits,
    )


def recommend(
    gpu: str | GpuSpec,
    *,
    family: str | None = None,
    task: str | None = None,
    min_ctx: int = 8192,
    min_tok_s: float = 15.0,
) -> list[ModelRecommendation]:
    """Recommend the best open-weight LLM configs (Sweet Spot, Max Quality, Fastest) for a GPU."""
    target_gpu = gpu if isinstance(gpu, GpuSpec) else resolve_gpu(gpu)
    return recommend_models(
        target_gpu,
        family=family,
        task=task,
        min_ctx=min_ctx,
        min_tok_s=min_tok_s,
    )
