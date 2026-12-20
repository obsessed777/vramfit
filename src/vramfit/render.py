from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from vramfit.models import CatalogModel, EstimateReport, GpuSpec, ModelRecommendation


def _bar(fraction: float, width: int = 10, color: str = "cyan") -> str:
    clamped = max(0.0, min(1.0, fraction))
    filled = round(clamped * width)
    return f"[{color}]{'█' * filled}[/{color}][dim]{'░' * (width - filled)}[/dim]"


def _format_hours(hours: float) -> str:
    if hours < 1.0:
        return f"~{max(1, round(hours * 60))}m"
    if hours < 24.0:
        return f"~{hours:.1f}h"
    return f"~{hours / 24.0:.1f}d"


def _format_tokens(tokens: int) -> str:
    if tokens >= 1_000_000_000:
        return f"{tokens / 1e9:g}B"
    if tokens >= 1_000_000:
        return f"{tokens / 1e6:g}M"
    if tokens >= 1_000:
        return f"{tokens / 1e3:g}K"
    return str(tokens)


def render_estimate_report(
    report: EstimateReport,
    *,
    version: str,
    console: Console | None = None,
) -> None:
    """Render a full VRAM + GPU compatibility report in the terminal."""
    out = console or Console()
    spec = report.spec
    mem = report.memory
    total = mem.total_gb

    params_text = f"{spec.total_params_b:.2f}B params"
    if spec.is_moe:
        params_text += f" ({spec.active_params_b:.2f}B active)"

    mode_details = [f"Mode: [bold]{report.mode.upper()}[/bold]"]
    mode_details.append(f"Quant: [bold]{report.quant}[/bold]")
    if report.mode == "inference":
        mode_details.append(f"KV: [bold]{report.kv_quant}[/bold]")
    else:
        if report.lora_rank:
            mode_details.append(f"LoRA r={report.lora_rank}")
        if report.optimizer:
            mode_details.append(f"Opt: [bold]{report.optimizer}[/bold]")
        ckpt_str = "on" if report.grad_checkpointing else "off"
        mode_details.append(f"GradCkpt: {ckpt_str}")
    mode_details.append(f"Context: [bold]{report.ctx:,}[/bold]")
    mode_details.append(f"Batch: [bold]{report.batch_size}[/bold]")

    header = (
        f"[bold cyan]vramfit v{version}[/bold cyan] | "
        f"[bold]{spec.model_id}[/bold] "
        f"({params_text}, {spec.attention_type}, {spec.num_layers} layers)\n"
        + " | ".join(mode_details)
    )
    out.print(Panel(header, border_style="cyan", expand=False))

    # Section 1: Memory Breakdown
    mem_table = Table(
        title="Memory Breakdown",
        title_justify="left",
        title_style="bold cyan",
        border_style="bright_black",
    )
    mem_table.add_column("Component", style="white")
    mem_table.add_column("VRAM (GB)", justify="right", style="bold")
    mem_table.add_column("Share", justify="left")

    rows: list[tuple[str, float, str]] = [
        (f"Model Weights ({report.quant})", mem.weights_gb, "cyan"),
    ]
    if mem.lora_adapters_gb > 0:
        rows.append((f"LoRA Adapters (r={report.lora_rank})", mem.lora_adapters_gb, "magenta"))
    if mem.kv_cache_gb > 0:
        rows.append((f"KV-Cache ({spec.attention_type})", mem.kv_cache_gb, "blue"))
    if mem.gradients_gb > 0:
        rows.append(("Gradients", mem.gradients_gb, "magenta"))
    if mem.optimizer_gb > 0:
        rows.append((f"Optimizer ({report.optimizer})", mem.optimizer_gb, "purple"))
    rows.append(
        (
            "Activations (ckpt)" if report.grad_checkpointing else "Activations",
            mem.activations_gb,
            "yellow",
        )
    )
    rows.append(("CUDA Overhead", mem.overhead_gb, "bright_black"))

    for label, value_gb, color in rows:
        share = value_gb / total if total > 0 else 0.0
        mem_table.add_row(
            label,
            f"{value_gb:.2f} GB",
            f"{_bar(share, color=color)} {share * 100:4.0f}%",
        )

    out.print(mem_table)
    out.print(f"[bold]TOTAL REQUIRED: {total:.2f} GB[/bold]\n")

    # Section 2: GPU Compatibility & Speed
    if report.gpu_fits:
        gpu_table = Table(
            title="GPU Compatibility & Speed",
            title_justify="left",
            title_style="bold cyan",
            box=None,
            pad_edge=False,
        )
        gpu_table.add_column("GPU", style="white")
        gpu_table.add_column("Usage", justify="left")
        gpu_table.add_column("Status", justify="left")
        gpu_table.add_column("Est. Speed", justify="left")

        for fit in report.gpu_fits:
            is_target = report.target_gpu is not None and fit.gpu.key == report.target_gpu.key
            prefix = "[bold green]● [/bold green]" if is_target else "  "
            name_str = f"[bold green]{fit.gpu.name}[/bold green]" if is_target else fit.gpu.name

            if fit.status == "fits":
                color, badge = "green", "[green][ FITS ][/green]"
            elif fit.status == "tight":
                color, badge = "yellow", "[yellow][ FITS (Tight) ][/yellow]"
            else:
                color, badge = "red", "[red][ OOM ][/red]"

            pct = fit.utilization * 100.0
            usage_str = f"{_bar(fit.utilization, color=color)} {pct:4.0f}%"

            if fit.status == "oom":
                speed_str = "[dim]—[/dim]"
            else:
                speed_str = f"~{fit.est_tok_s:.0f} tok/s"
                if fit.train_hours is not None and report.tokens:
                    speed_str += (
                        f" | {_format_tokens(report.tokens)} tok {_format_hours(fit.train_hours)}"
                    )
                if is_target:
                    speed_str = f"[green]{speed_str}[/green]"

            gpu_table.add_row(prefix + name_str, usage_str, badge, speed_str)

        out.print(gpu_table)
        out.print()

    # Section 3: Auto-fit tip box
    if report.fit_limits is not None:
        lim = report.fit_limits
        if lim.max_batch_size == 0 and lim.max_ctx == 0:
            if report.mode == "full":
                suggestion = "Try `--mode qlora` or `--opt adamw_8bit` to drastically reduce VRAM."
            elif report.mode == "lora":
                suggestion = "Try `--mode qlora` (4-bit base weights) to cut VRAM in half."
            else:
                suggestion = "Try a smaller quant (e.g. `--quant q4_k_m`) or a smaller model."
            tip = (
                f"[bold red]Does not fit:[/bold red] Even at batch=1 and ctx=512, "
                f"this config exceeds {lim.gpu.name}. {suggestion}"
            )
            border = "red"
        else:
            tip = (
                f"[bold green]Tip:[/bold green] On [bold]{lim.gpu.name}[/bold], "
                f"max [bold]batch_size = {lim.max_batch_size}[/bold] (at ctx {report.ctx:,}) "
                f"or max [bold]ctx = {lim.max_ctx:,}[/bold] (at batch {report.batch_size})."
            )
            border = "green"
        out.print(Panel(tip, border_style=border, expand=False))


def _format_ctx_short(ctx: int) -> str:
    if ctx >= 1024 and ctx % 1024 == 0:
        return f"{ctx // 1024}k"
    return f"{ctx:,}"


def render_recommendations(
    gpu: GpuSpec,
    recommendations: list[ModelRecommendation],
    *,
    family: str | None = None,
    task: str | None = None,
    auto_detected: bool = False,
    version: str,
    console: Console | None = None,
) -> None:
    """Render smart model recommendations in a compact layout that fits 80-col terminals."""
    out = console or Console()
    wide = out.width >= 105

    auto_tag = " [dim](auto)[/dim]" if auto_detected else ""
    filters = [f"GPU: [bold green]{gpu.name}[/bold green]{auto_tag}"]
    if gpu.usable_vram_gb != gpu.vram_gb:
        filters.append(f"Usable: {gpu.usable_vram_gb:g} GB")
    if family:
        filters.append(f"Family: [bold]{family}[/bold]")
    if task:
        filters.append(f"Task: [bold]{task}[/bold]")

    header = f"[bold cyan]vramfit pick v{version}[/bold cyan] | " + " | ".join(filters)
    out.print(Panel(header, border_style="cyan", expand=False))

    if not recommendations:
        out.print(
            "[bold red]No catalog models fit comfortably on this GPU with the chosen filters.[/bold red]"
        )
        return

    table = Table(
        title="Recommended Open-Weight Models",
        title_justify="left",
        title_style="bold cyan",
        border_style="bright_black",
    )
    table.add_column("Pick", style="bold", no_wrap=True)
    table.add_column("Model", style="white", no_wrap=True)
    table.add_column("Quant", justify="center", style="cyan", no_wrap=True)
    table.add_column("Ctx", justify="right", no_wrap=True)
    table.add_column("VRAM", justify="right", no_wrap=True)
    table.add_column("Speed", justify="right", style="green", no_wrap=True)
    if wide:
        table.add_column("Ollama", style="dim", no_wrap=True)

    tier_display = {
        "Balanced (Sweet Spot)": ("Sweet Spot", "bold green"),
        "Max Quality": ("Max Quality", "bold magenta"),
        "Fastest": ("Fastest", "bold cyan"),
    }

    for rec in recommendations:
        label, t_style = tier_display.get(rec.tier, (rec.tier, "bold"))
        vram_str = f"{rec.vram_gb:.1f} GB ({rec.utilization * 100:.0f}%)"
        row = [
            f"[{t_style}]{label}[/{t_style}]",
            rec.model.display_name,
            rec.quant,
            _format_ctx_short(rec.recommended_ctx),
            vram_str,
            f"~{rec.est_tok_s:.0f} t/s",
        ]
        if wide:
            row.append(f"ollama run {rec.model.ollama_tag}" if rec.model.ollama_tag else "—")
        table.add_row(*row)

    out.print(table)

    top = recommendations[0]
    if top.model.ollama_tag:
        out.print(
            f"[bold green]Quick run:[/bold green] [bold]ollama run {top.model.ollama_tag}[/bold]  "
            f"[dim](HF: {top.model.spec.model_id})[/dim]"
        )


def render_gpu_list(gpus: tuple[GpuSpec, ...], console: Console | None = None) -> None:
    """Print the built-in GPU catalog in a compact layout that fits 80-col terminals."""
    out = console or Console()
    wide = out.width >= 95

    table = Table(
        title="Built-in GPU Profiles",
        title_justify="left",
        title_style="bold cyan",
        border_style="bright_black",
    )
    table.add_column("Key", style="bold cyan", no_wrap=True)
    table.add_column("Name", style="white", no_wrap=True)
    table.add_column("VRAM", justify="right", no_wrap=True)
    table.add_column("BW", justify="right", no_wrap=True)
    table.add_column("TFLOPS", justify="right", no_wrap=True)
    if wide:
        table.add_column("Category", style="dim", no_wrap=True)

    for gpu in gpus:
        vram_str = (
            f"{gpu.vram_gb:g}G ({gpu.usable_vram_gb:g}G)"
            if gpu.usable_vram_gb != gpu.vram_gb
            else f"{gpu.vram_gb:g} GB"
        )
        row = [
            gpu.key,
            gpu.name,
            vram_str,
            f"{gpu.bandwidth_gb_s:g} GB/s",
            f"{gpu.fp16_tflops:g}",
        ]
        if wide:
            row.append(gpu.category)
        table.add_row(*row)
    out.print(table)
    out.print(
        "[dim]Tip: You can type natural names without quotes (e.g. `vramfit pick rtx 4060 ti 8gb`) "
        "or any custom size (`24gb`).[/dim]"
    )


def render_model_list(
    models: list[CatalogModel],
    *,
    family: str | None = None,
    task: str | None = None,
    console: Console | None = None,
) -> None:
    """Print the built-in open-weight LLM catalog."""
    out = console or Console()
    wide = out.width >= 105

    title = "Built-in Open-Weight Models"
    if family:
        title += f" (family: {family})"
    if task:
        title += f" (task: {task})"

    table = Table(title=title, title_justify="left", title_style="bold cyan", border_style="bright_black")
    table.add_column("Model", style="bold white", no_wrap=True)
    table.add_column("Params", justify="right", style="cyan", no_wrap=True)
    table.add_column("Family", style="magenta", no_wrap=True)
    table.add_column("Max Ctx", justify="right", no_wrap=True)
    table.add_column("Tasks", style="dim")
    if wide:
        table.add_column("Hugging Face ID", style="dim", no_wrap=True)

    for m in models:
        spec = m.spec
        if spec.is_moe:
            params_str = f"{spec.total_params_b:.1f}B ({spec.active_params_b:.1f}B)"
        else:
            params_str = f"{spec.total_params_b:.1f}B"
        row = [
            m.display_name,
            params_str,
            m.family,
            _format_ctx_short(spec.max_position_embeddings),
            ", ".join(m.tasks),
        ]
        if wide:
            row.append(spec.model_id)
        table.add_row(*row)

    out.print(table)
    out.print(
        f"[dim]Total: {len(models)} models. "
        "Tip: `vramfit check <any-hf-repo>` works with any Hugging Face model.[/dim]"
    )
