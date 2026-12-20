from __future__ import annotations

import json
import re
import sys
from typing import Optional

import typer
from rich.console import Console
from rich.prompt import Prompt

from vramfit import __version__, detect_local_gpu, estimate, recommend, resolve_gpu
from vramfit.catalog import filter_catalog
from vramfit.gpus import GPU_CATALOG, find_matching_gpus
from vramfit.hf_client import ModelConfigError
from vramfit.models import GpuSpec
from vramfit.render import (
    render_estimate_report,
    render_gpu_list,
    render_model_list,
    render_recommendations,
)

KNOWN_SUBCOMMANDS = {"check", "pick", "gpus", "models", "ui"}


def _preprocess_argv(argv: list[str]) -> list[str]:
    """Allow shorthand `vramfit <model>` (without `check`) and unquoted multi-word `-g`."""
    if argv and argv[0] not in KNOWN_SUBCOMMANDS and not argv[0].startswith("-"):
        argv = ["check", *argv]

    merged: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-g", "--gpu"):
            merged.append(arg)
            i += 1
            parts: list[str] = []
            while i < len(argv) and not argv[i].startswith("-"):
                parts.append(argv[i])
                i += 1
            if parts:
                merged.append(" ".join(parts))
        else:
            merged.append(arg)
            i += 1
    return merged


class _VramfitApp(typer.Typer):
    def __call__(self, *args, **kwargs):
        sys.argv[1:] = _preprocess_argv(sys.argv[1:])
        return super().__call__(*args, **kwargs)


app = _VramfitApp(
    name="vramfit",
    help=(
        "Estimate LLM VRAM, GPU compatibility, speed, and pick the best local model for your GPU.\n\n"
        "Quick start: run `vramfit pick` to auto-detect your GPU, or `vramfit qwen3:8b` to check a model."
    ),
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"vramfit {__version__}")
        raise typer.Exit()


@app.callback()
def _root_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show vramfit version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    pass


def main() -> None:
    """CLI entry point."""
    app()


def _resolve_gpu_interactive(query: str, *, as_json: bool = False) -> GpuSpec:
    """Resolve GPU query; if multiple VRAM variants match, ask the user to pick one."""
    matches = find_matching_gpus(query)
    if not matches:
        # Delegate to resolve_gpu to produce the standard helpful ValueError
        return resolve_gpu(query)
    if len(matches) == 1:
        return matches[0]

    # Ambiguous match (e.g. '4060ti' -> 8 GB vs 16 GB, 'a100' -> 40 GB vs 80 GB)
    if as_json or not sys.stdin.isatty():
        options = ", ".join(f"{g.key} ({g.name})" for g in matches)
        raise ValueError(
            f"Multiple GPUs match '{query}': {options}. Specify VRAM explicitly (e.g. '4060ti 8gb')."
        )

    console.print(f"[bold yellow]Multiple GPUs match '{query}':[/bold yellow]")
    for idx, gpu in enumerate(matches, start=1):
        console.print(f"  [bold cyan][{idx}][/bold cyan] {gpu.name}")

    choices = [str(i) for i in range(1, len(matches) + 1)]
    picked = Prompt.ask("Choose GPU", choices=choices, default="1", console=console)
    return matches[int(picked) - 1]


def parse_token_count(raw: str) -> int:
    """Parse human-friendly token counts like '10M', '1.5B', '500K', or '100000'."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmbKMB]?)\s*", raw)
    if not match:
        raise ValueError(f"Invalid token count '{raw}'. Examples: 500K, 10M, 1.5B.")
    value = float(match.group(1))
    suffix = match.group(2).lower()
    mult = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[suffix]
    return int(value * mult)


@app.command()
def check(
    model: str = typer.Argument(..., help="Hugging Face model ID or local path to config.json"),
    mode: str = typer.Option(
        "inference", "--mode", "-m", help="Mode: inference, qlora, lora, full"
    ),
    quant: Optional[str] = typer.Option(
        None,
        "--quant",
        "-q",
        help="Weight precision (fp32, fp16, bf16, fp8, int8, q8_0, q6_k, q4_k_m, nf4, int4)",
    ),
    kv_quant: Optional[str] = typer.Option(
        None, "--kv-quant", help="KV-cache precision for inference (default: fp16)"
    ),
    ctx: int = typer.Option(4096, "--ctx", "-c", help="Context length in tokens"),
    batch_size: int = typer.Option(1, "--batch", "-b", help="Batch size"),
    gpu: Optional[str] = typer.Option(
        None, "--gpu", "-g", help="Target GPU key (e.g. rtx4090, rtx3060, mac36, a100, 24gb)"
    ),
    optimizer: Optional[str] = typer.Option(
        None, "--opt", help="Optimizer for training (adamw, adamw_8bit, paged_adamw_8bit, sgd)"
    ),
    lora_rank: int = typer.Option(16, "--lora-rank", "-r", help="LoRA rank (for lora/qlora)"),
    grad_ckpt: Optional[bool] = typer.Option(
        None,
        "--grad-ckpt/--no-grad-ckpt",
        help="Enable/disable gradient checkpointing in training modes (default: on)",
    ),
    tokens: Optional[str] = typer.Option(
        None, "--tokens", "-t", help="Training token budget for time estimate (e.g. 10M, 1B)"
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass local HF config cache"),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON output"),
) -> None:
    """Estimate VRAM, GPU compatibility, throughput, and max batch/ctx for a model."""
    try:
        parsed_tokens = parse_token_count(tokens) if tokens else None
        if gpu and gpu.strip().lower() != "auto":
            resolved_gpu = _resolve_gpu_interactive(gpu, as_json=as_json)
        else:
            resolved_gpu = detect_local_gpu()
        report = estimate(
            model,
            mode=mode,
            quant=quant,
            kv_quant=kv_quant,
            ctx=ctx,
            batch_size=batch_size,
            optimizer=optimizer,
            lora_rank=lora_rank,
            grad_checkpointing=grad_ckpt,
            gpu=resolved_gpu,
            tokens=parsed_tokens,
            use_cache=not no_cache,
        )
    except (ModelConfigError, ValueError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if as_json:
        console.print_json(json.dumps(report.to_dict()))
    else:
        render_estimate_report(report, version=__version__, console=console)


@app.command()
def pick(
    gpu_words: Optional[list[str]] = typer.Argument(
        None,
        help="Your GPU name without quotes, e.g. `vramfit pick rtx 4060 ti 8gb`",
    ),
    gpu: Optional[str] = typer.Option(
        None,
        "--gpu",
        "-g",
        help="Your GPU (e.g. `4060ti 8gb`, `rtx 4090`, `mac 36`, `a100`, `16gb`)",
    ),
    family: Optional[str] = typer.Option(
        None, "--family", "-f", help="Model family (qwen, llama, deepseek, gemma, mistral, phi)"
    ),
    task: Optional[str] = typer.Option(
        None, "--task", "-t", help="Task focus (general, chat, coding, reasoning)"
    ),
    min_ctx: int = typer.Option(8192, "--min-ctx", help="Minimum usable context length"),
    min_speed: float = typer.Option(15.0, "--min-speed", help="Minimum comfortable tok/s"),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON output"),
) -> None:
    """Auto-pick the best open-weight LLM (size, quant, context) for your GPU."""
    gpu_parts = [p for p in [gpu, *(gpu_words or [])] if p]
    gpu_query = " ".join(gpu_parts).strip()
    auto_detected = False

    try:
        if not gpu_query or gpu_query.lower() == "auto":
            detected = detect_local_gpu()
            if detected is None:
                console.print(
                    "[bold red]Error:[/bold red] Could not auto-detect a local GPU. "
                    "Pass it explicitly, e.g. `vramfit pick rtx 4060 ti 8gb` or `vramfit pick 16gb`."
                )
                raise typer.Exit(code=1)
            target_gpu = detected
            auto_detected = True
        else:
            target_gpu = _resolve_gpu_interactive(gpu_query, as_json=as_json)

        recs = recommend(
            target_gpu,
            family=family,
            task=task,
            min_ctx=min_ctx,
            min_tok_s=min_speed,
        )
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if as_json:
        payload = {
            "gpu": target_gpu.name,
            "auto_detected": auto_detected,
            "usable_vram_gb": target_gpu.usable_vram_gb,
            "recommendations": [r.to_dict() for r in recs],
        }
        console.print_json(json.dumps(payload))
    else:
        render_recommendations(
            target_gpu,
            recs,
            family=family,
            task=task,
            auto_detected=auto_detected,
            version=__version__,
            console=console,
        )


@app.command()
def gpus() -> None:
    """List all built-in GPU profiles."""
    render_gpu_list(GPU_CATALOG, console=console)


@app.command()
def models(
    family: Optional[str] = typer.Option(
        None, "--family", "-f", help="Filter by family (qwen, llama, deepseek, gemma, mistral, phi)"
    ),
    task: Optional[str] = typer.Option(
        None, "--task", "-t", help="Filter by task (general, chat, coding, reasoning)"
    ),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON output"),
) -> None:
    """List all built-in open-weight LLM profiles used by `vramfit pick`."""
    try:
        items = filter_catalog(family=family, task=task)
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if as_json:
        payload = [
            {
                "display_name": m.display_name,
                "model_id": m.spec.model_id,
                "family": m.family,
                "total_params_b": round(m.spec.total_params_b, 2),
                "active_params_b": round(m.spec.active_params_b, 2),
                "max_ctx": m.spec.max_position_embeddings,
                "tasks": list(m.tasks),
                "ollama_tag": m.ollama_tag,
            }
            for m in items
        ]
        console.print_json(json.dumps(payload))
    else:
        render_model_list(items, family=family, task=task, console=console)


@app.command()
def ui(
    gpu_words: Optional[list[str]] = typer.Argument(
        None,
        help="Optional GPU name (auto-detects local GPU if omitted)",
    ),
    gpu: Optional[str] = typer.Option(
        None, "--gpu", "-g", help="Optional GPU profile to start with"
    ),
) -> None:
    """Launch the interactive Tokyo Night TUI (search, filter, live VRAM inspector)."""
    from vramfit.tui import run_tui

    gpu_parts = [p for p in [gpu, *(gpu_words or [])] if p]
    gpu_query = " ".join(gpu_parts).strip()
    auto_detected = False
    target_gpu: GpuSpec | None = None

    try:
        if gpu_query and gpu_query.lower() != "auto":
            target_gpu = _resolve_gpu_interactive(gpu_query, as_json=False)
        else:
            target_gpu = detect_local_gpu()
            auto_detected = target_gpu is not None
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    run_tui(target_gpu, auto_detected=auto_detected)


if __name__ == "__main__":
    main()
