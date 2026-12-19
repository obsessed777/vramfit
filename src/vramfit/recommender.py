from __future__ import annotations

import math

from vramfit.catalog import OPEN_MODEL_CATALOG, SUPPORTED_FAMILIES, SUPPORTED_TASKS
from vramfit.memory import estimate_memory
from vramfit.models import CatalogModel, GpuSpec, ModelRecommendation
from vramfit.perf import estimate_inference_tok_s
from vramfit.solver import find_max_ctx

# Candidate quantizations ordered from highest quality to most compact (avoiding degraded 2-bit).
CANDIDATE_QUANTS: tuple[tuple[str, float], ...] = (
    ("bf16", 1.00),
    ("int8", 0.99),
    ("q6_k", 0.975),
    ("q4_k_m", 0.945),
)

NICE_CTX_STEPS = (4096, 8192, 16384, 32768, 65536)


def _round_nice_ctx(raw_ctx: int) -> int:
    best = 4096
    for step in NICE_CTX_STEPS:
        if raw_ctx >= step:
            best = step
    return best


def _filter_catalog(
    family: str | None = None,
    task: str | None = None,
) -> list[CatalogModel]:
    models = list(OPEN_MODEL_CATALOG)
    if family:
        fam = family.strip().lower()
        models = [m for m in models if m.family == fam or fam in m.display_name.lower()]
        if not models:
            raise ValueError(
                f"Unknown model family '{family}'. Available: {', '.join(SUPPORTED_FAMILIES)}"
            )
    if task:
        t = task.strip().lower()
        if t not in SUPPORTED_TASKS:
            raise ValueError(
                f"Unknown task '{task}'. Available: {', '.join(SUPPORTED_TASKS)}"
            )
        models = [m for m in models if t in m.tasks]
    else:
        general_models = [m for m in models if "general" in m.tasks]
        if general_models:
            models = general_models
    return models


def _speed_comfort_score(tok_s: float) -> float:
    """Smooth 0..100 comfort score: <15 tok/s feels sluggish, 30-45+ is faster than reading."""
    if tok_s <= 0:
        return 0.0
    return min(100.0, 100.0 * (1.0 - math.exp(-tok_s / 20.0)))


def recommend_models(
    gpu: GpuSpec,
    *,
    family: str | None = None,
    task: str | None = None,
    min_ctx: int = 8192,
    min_tok_s: float = 15.0,
    max_utilization: float = 0.92,
) -> list[ModelRecommendation]:
    """Recommend the best open-weight model configs (Sweet Spot, Max Quality, Fastest) for a GPU."""
    candidates_pool = _filter_catalog(family=family, task=task)
    scored: list[tuple[float, float, ModelRecommendation]] = []

    for cat_model in candidates_pool:
        target_ctx = min(min_ctx, cat_model.spec.max_position_embeddings)
        best_for_model: tuple[float, float, ModelRecommendation] | None = None

        for quant, quality_mult in CANDIDATE_QUANTS:
            report = estimate_memory(
                cat_model.spec,
                mode="inference",
                quant=quant,
                kv_quant="fp16",
                ctx=target_ctx,
                batch_size=1,
            )
            util = report.total_gb / gpu.usable_vram_gb
            if util > max_utilization:
                continue

            tok_s = estimate_inference_tok_s(
                cat_model.spec,
                gpu,
                quant=quant,
                kv_cache_gb=report.memory.kv_cache_gb,
                batch_size=1,
            )
            if tok_s < min_tok_s:
                continue

            raw_max_ctx = find_max_ctx(report, gpu, vram_headroom=0.92)
            rec_ctx = max(target_ctx, _round_nice_ctx(raw_max_ctx))
            rec_ctx = min(rec_ctx, cat_model.spec.max_position_embeddings)

            # Recompute VRAM at the recommended comfortable context
            final_report = estimate_memory(
                cat_model.spec,
                mode="inference",
                quant=quant,
                kv_quant="fp16",
                ctx=rec_ctx,
                batch_size=1,
            )
            final_util = final_report.total_gb / gpu.usable_vram_gb
            if final_util > 0.95:
                rec_ctx = target_ctx
                final_report = report
                final_util = util

            final_tok_s = estimate_inference_tok_s(
                cat_model.spec,
                gpu,
                quant=quant,
                kv_cache_gb=final_report.memory.kv_cache_gb,
                batch_size=1,
            )

            eff_quality = cat_model.quality_score * quality_mult
            speed_score = _speed_comfort_score(final_tok_s)
            headroom_bonus = 2.5 if final_util <= 0.85 else 0.0
            balanced_score = 0.78 * eff_quality + 0.22 * speed_score + headroom_bonus

            rec = ModelRecommendation(
                tier="Balanced (Sweet Spot)",
                model=cat_model,
                quant=quant,
                recommended_ctx=rec_ctx,
                vram_gb=final_report.total_gb,
                utilization=final_util,
                est_tok_s=final_tok_s,
                score=balanced_score,
            )
            if best_for_model is None or balanced_score > best_for_model[0]:
                best_for_model = (balanced_score, eff_quality, rec)

        if best_for_model is not None:
            scored.append(best_for_model)

    if not scored:
        # Relax speed constraint once if GPU is very small or slow (e.g. 16GB Mac)
        if min_tok_s > 5.0:
            return recommend_models(
                gpu,
                family=family,
                task=task,
                min_ctx=min(min_ctx, 4096),
                min_tok_s=5.0,
                max_utilization=0.95,
            )
        return []

    picks: list[ModelRecommendation] = []
    used_ids: set[str] = set()

    # 1. Balanced (Sweet Spot)
    scored.sort(key=lambda item: item[0], reverse=True)
    sweet = scored[0][2]
    picks.append(sweet)
    used_ids.add(sweet.model.spec.model_id)

    # 2. Max Quality (if distinct from Sweet Spot)
    by_quality = sorted(scored, key=lambda item: (item[1], item[0]), reverse=True)
    for _, _, candidate in by_quality:
        if candidate.model.spec.model_id not in used_ids:
            picks.append(
                ModelRecommendation(
                    tier="Max Quality",
                    model=candidate.model,
                    quant=candidate.quant,
                    recommended_ctx=candidate.recommended_ctx,
                    vram_gb=candidate.vram_gb,
                    utilization=candidate.utilization,
                    est_tok_s=candidate.est_tok_s,
                    score=candidate.score,
                )
            )
            used_ids.add(candidate.model.spec.model_id)
            break

    # 3. Fastest (highest tok/s among remaining distinct models)
    by_speed = sorted(scored, key=lambda item: item[2].est_tok_s, reverse=True)
    for _, _, candidate in by_speed:
        if candidate.model.spec.model_id not in used_ids:
            picks.append(
                ModelRecommendation(
                    tier="Fastest",
                    model=candidate.model,
                    quant=candidate.quant,
                    recommended_ctx=candidate.recommended_ctx,
                    vram_gb=candidate.vram_gb,
                    utilization=candidate.utilization,
                    est_tok_s=candidate.est_tok_s,
                    score=candidate.score,
                )
            )
            used_ids.add(candidate.model.spec.model_id)
            break

    return picks
