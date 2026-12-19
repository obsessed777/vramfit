from __future__ import annotations

from vramfit.memory import estimate_memory
from vramfit.models import EstimateReport, FitLimits, GpuSpec


def find_max_batch_size(
    report: EstimateReport,
    gpu: GpuSpec,
    *,
    vram_headroom: float = 0.95,
    max_search: int = 256,
) -> int:
    """Binary search for the largest batch_size that fits on the GPU at report.ctx."""
    budget_gb = gpu.usable_vram_gb * vram_headroom

    def fits(batch: int) -> bool:
        trial = estimate_memory(
            report.spec,
            mode=report.mode,
            quant=report.quant,
            kv_quant=None if report.kv_quant == "none" else report.kv_quant,
            ctx=report.ctx,
            batch_size=batch,
            optimizer=report.optimizer,
            lora_rank=report.lora_rank or 16,
            grad_checkpointing=report.grad_checkpointing,
        )
        return trial.total_gb <= budget_gb

    if not fits(1):
        return 0

    lo, hi = 1, max_search
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def find_max_ctx(
    report: EstimateReport,
    gpu: GpuSpec,
    *,
    vram_headroom: float = 0.95,
    step: int = 512,
) -> int:
    """Binary search for the largest context length (multiple of step) that fits on the GPU."""
    budget_gb = gpu.usable_vram_gb * vram_headroom
    cap = min(report.spec.max_position_embeddings, 131072)
    max_steps = max(1, cap // step)

    def fits(num_steps: int) -> bool:
        trial = estimate_memory(
            report.spec,
            mode=report.mode,
            quant=report.quant,
            kv_quant=None if report.kv_quant == "none" else report.kv_quant,
            ctx=num_steps * step,
            batch_size=report.batch_size,
            optimizer=report.optimizer,
            lora_rank=report.lora_rank or 16,
            grad_checkpointing=report.grad_checkpointing,
        )
        return trial.total_gb <= budget_gb

    if not fits(1):
        return 0

    lo, hi = 1, max_steps
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo * step


def solve_fit_limits(
    report: EstimateReport,
    gpu: GpuSpec,
    *,
    vram_headroom: float = 0.95,
) -> FitLimits:
    """Compute both max batch_size (at current ctx) and max ctx (at current batch_size)."""
    return FitLimits(
        gpu=gpu,
        max_batch_size=find_max_batch_size(report, gpu, vram_headroom=vram_headroom),
        max_ctx=find_max_ctx(report, gpu, vram_headroom=vram_headroom),
    )
