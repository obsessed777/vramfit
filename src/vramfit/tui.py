from __future__ import annotations

from dataclasses import dataclass

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Input, Static

from vramfit import __version__
from vramfit.catalog import OPEN_MODEL_CATALOG, SUPPORTED_FAMILIES
from vramfit.gpus import detect_local_gpu, resolve_gpu
from vramfit.memory import estimate_memory
from vramfit.models import CatalogModel, EstimateReport, GpuFitResult, GpuSpec
from vramfit.perf import evaluate_gpu_fit
from vramfit.recommender import recommend_models
from vramfit.solver import solve_fit_limits

MODES = ("inference", "qlora", "lora")
QUANTS = ("auto", "q4_k_m", "q6_k", "int8", "bf16")
CTX_STEPS = (4096, 8192, 16384, 32768)
FAMILIES = ("all", *SUPPORTED_FAMILIES)
QUICK_GPU_KEYS = (
    "rtx4060ti8",
    "rtx3060",
    "rtx4060ti16",
    "rtx4090",
    "rtx5090",
    "m3_max_36",
    "a100_80",
    "h100",
)


@dataclass(frozen=True)
class _RowEntry:
    model: CatalogModel
    report: EstimateReport
    fit: GpuFitResult
    is_sweet_spot: bool


def _bar_str(fraction: float, width: int = 12, color: str = "cyan") -> str:
    clamped = max(0.0, min(1.0, fraction))
    filled = round(clamped * width)
    return f"[{color}]{'█' * filled}[/{color}][#414868]{'░' * (width - filled)}[/#414868]"


def _ctx_label(ctx: int) -> str:
    return f"{ctx // 1024}k" if ctx >= 1024 and ctx % 1024 == 0 else str(ctx)


class VramfitTUI(App[None]):
    """Interactive Tokyo Night TUI for exploring LLM VRAM & GPU fit."""

    TITLE = "vramfit"
    CSS = """
    Screen {
        background: #1a1b26;
        color: #c0caf5;
    }
    #topbar {
        dock: top;
        height: 3;
        background: #24283b;
        color: #c0caf5;
        padding: 1 2;
        border-bottom: solid #3b4261;
    }
    #filterbar {
        height: 3;
        padding: 0 1;
        margin: 1 1 0 1;
        align-vertical: middle;
    }
    #search {
        width: 34;
        background: #1f2335;
        border: tall #3b4261;
        color: #c0caf5;
    }
    #search:focus {
        border: tall #7dcfff;
    }
    #chips {
        width: 1fr;
        padding: 1 2;
        color: #a9b1d6;
    }
    #main {
        height: 1fr;
        margin: 1;
    }
    #left-pane {
        width: 62%;
        border: round #7aa2f7;
        background: #1a1b26;
        padding: 0 1;
        margin-right: 1;
    }
    #right-pane {
        width: 38%;
        border: round #7dcfff;
        background: #1f2335;
        padding: 1 2;
    }
    DataTable {
        height: 1fr;
        background: #1a1b26;
    }
    DataTable > .datatable--header {
        background: #24283b;
        color: #7dcfff;
        text-style: bold;
    }
    DataTable > .datatable--cursor {
        background: #2e3c64;
        color: #ffffff;
        text-style: bold;
    }
    Footer {
        background: #1f2335;
        color: #a9b1d6;
    }
    """

    BINDINGS = [
        Binding("/", "focus_search", "Search"),
        Binding("m", "cycle_mode", "Mode"),
        Binding("q", "cycle_quant", "Quant"),
        Binding("c", "cycle_ctx", "Ctx"),
        Binding("f", "cycle_family", "Family"),
        Binding("g", "cycle_gpu", "GPU"),
        Binding("enter", "copy_command", "Copy cmd"),
        Binding("escape", "blur_or_quit", "Back/Quit"),
    ]

    def __init__(self, initial_gpu: GpuSpec | None = None, auto_detected: bool = False) -> None:
        super().__init__()
        self._gpu_list: list[GpuSpec] = []
        if initial_gpu is not None:
            self._gpu_list.append(initial_gpu)
        for key in QUICK_GPU_KEYS:
            spec = resolve_gpu(key)
            if all(g.key != spec.key for g in self._gpu_list):
                self._gpu_list.append(spec)

        self._gpu_idx = 0
        self._auto_detected_key = initial_gpu.key if (initial_gpu and auto_detected) else None
        self._mode_idx = 0
        self._quant_idx = 0
        self._ctx_idx = 1  # default 8192
        self._family_idx = 0
        self._search_query = ""
        self._rows: list[_RowEntry] = []

    @property
    def active_gpu(self) -> GpuSpec:
        return self._gpu_list[self._gpu_idx]

    @property
    def active_mode(self) -> str:
        return MODES[self._mode_idx]

    @property
    def active_quant(self) -> str:
        return QUANTS[self._quant_idx]

    @property
    def active_ctx(self) -> int:
        return CTX_STEPS[self._ctx_idx]

    @property
    def active_family(self) -> str:
        return FAMILIES[self._family_idx]

    def compose(self) -> ComposeResult:
        yield Static("", id="topbar")
        with Horizontal(id="filterbar"):
            yield Input(placeholder="Filter models (e.g. qwen, 8b, coding)...", id="search")
            yield Static("", id="chips")
        with Horizontal(id="main"):
            with Vertical(id="left-pane"):
                yield DataTable(id="model-table", cursor_type="row", zebra_stripes=False)
            yield Static("", id="right-pane")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#model-table", DataTable)
        table.add_columns("Model", "Quant", "Ctx", "VRAM", "Speed", "Fit")
        self._refresh_all()
        table.focus()

    def _pick_auto_quant(self, model: CatalogModel) -> str:
        if self.active_mode == "qlora":
            return "nf4"
        if self.active_mode == "lora":
            return "bf16"
        # In inference + auto, pick highest quality quant that fits within 92% VRAM
        for q in ("bf16", "int8", "q6_k", "q4_k_m"):
            rep = estimate_memory(
                model.spec,
                mode="inference",
                quant=q,
                ctx=min(self.active_ctx, model.spec.max_position_embeddings),
            )
            if rep.total_gb <= self.active_gpu.usable_vram_gb * 0.92:
                return q
        return "q4_k_m"

    def _refresh_all(self) -> None:
        gpu = self.active_gpu
        auto_dot = (
            " [bold #9ece6a]● auto[/bold #9ece6a]"
            if self._auto_detected_key == gpu.key
            else ""
        )
        topbar = self.query_one("#topbar", Static)
        topbar.update(
            f"[bold #7dcfff]vramfit TUI v{__version__}[/bold #7dcfff]   │   "
            f"GPU: [bold #9ece6a]{gpu.name}[/bold #9ece6a]{auto_dot}   │   "
            f"Mode: [bold #bb9af7]{self.active_mode.upper()}[/bold #bb9af7]   │   "
            f"Quant: [bold #7aa2f7]{self.active_quant}[/bold #7aa2f7]   │   "
            f"Ctx: [bold #e0af68]{_ctx_label(self.active_ctx)}[/bold #e0af68]"
        )

        chips = self.query_one("#chips", Static)
        fam_label = "All" if self.active_family == "all" else self.active_family
        chips.update(
            f"Family [f]: [bold #7dcfff]{fam_label}[/bold #7dcfff]   "
            f"Mode [m]: [bold #bb9af7]{self.active_mode}[/bold #bb9af7]   "
            f"Quant [q]: [bold #7aa2f7]{self.active_quant}[/bold #7aa2f7]   "
            f"Ctx [c]: [bold #e0af68]{_ctx_label(self.active_ctx)}[/bold #e0af68]"
        )

        left_pane = self.query_one("#left-pane", Vertical)
        left_pane.border_title = f"Models for {gpu.name}"

        # Identify sweet spot model for current GPU in inference mode
        sweet_id: str | None = None
        if self.active_mode == "inference":
            fam_arg = None if self.active_family == "all" else self.active_family
            recs = recommend_models(gpu, family=fam_arg, min_ctx=min(self.active_ctx, 8192))
            if recs:
                sweet_id = recs[0].model.spec.model_id

        q_text = self._search_query.strip().lower()
        entries: list[_RowEntry] = []
        for m in OPEN_MODEL_CATALOG:
            if self.active_family != "all" and m.family != self.active_family:
                continue
            if q_text:
                haystack = f"{m.display_name} {m.spec.model_id} {m.family} {' '.join(m.tasks)}".lower()
                if not all(tok in haystack for tok in q_text.split()):
                    continue

            quant = self._pick_auto_quant(m) if self.active_quant == "auto" else self.active_quant
            ctx = min(self.active_ctx, m.spec.max_position_embeddings)
            rep = estimate_memory(m.spec, mode=self.active_mode, quant=quant, ctx=ctx)
            fit = evaluate_gpu_fit(rep, gpu)
            entries.append(
                _RowEntry(
                    model=m,
                    report=rep,
                    fit=fit,
                    is_sweet_spot=(m.spec.model_id == sweet_id),
                )
            )

        # Sort: Sweet Spot first, then Fits/Tight by quality desc, then OOM by VRAM asc
        def _sort_key(e: _RowEntry) -> tuple:
            if e.is_sweet_spot:
                return (0, -e.model.quality_score)
            if e.fit.status in ("fits", "tight"):
                return (1, -e.model.quality_score)
            return (2, e.report.total_gb)

        entries.sort(key=_sort_key)
        self._rows = entries

        table = self.query_one("#model-table", DataTable)
        table.clear()
        for entry in entries:
            m = entry.model
            rep = entry.report
            fit = entry.fit
            pct = fit.utilization * 100.0
            vram_txt = f"{rep.total_gb:.1f}G ({pct:.0f}%)"
            speed_txt = "—" if fit.status == "oom" else f"~{fit.est_tok_s:.0f} t/s"

            if entry.is_sweet_spot:
                badge = Text("★ Sweet Spot", style="bold #9ece6a")
            elif fit.status == "fits":
                badge = Text("Fits", style="#9ece6a")
            elif fit.status == "tight":
                badge = Text("Tight", style="#e0af68")
            else:
                badge = Text("OOM", style="#f7768e")

            name_style = "#565f89" if fit.status == "oom" else "#c0caf5"
            table.add_row(
                Text(m.display_name, style=name_style),
                Text(rep.quant, style="#7dcfff" if fit.status != "oom" else "#565f89"),
                Text(_ctx_label(rep.ctx), style=name_style),
                Text(vram_txt, style="#f7768e" if fit.status == "oom" else name_style),
                Text(speed_txt, style="#9ece6a" if fit.status != "oom" else "#565f89"),
                badge,
            )

        if self._rows:
            table.move_cursor(row=0)
            self._update_inspector(0)
        else:
            pane = self.query_one("#right-pane", Static)
            pane.border_title = "Inspector"
            pane.update("[dim]No models match the current filter.[/dim]")

    def _update_inspector(self, row_index: int) -> None:
        pane = self.query_one("#right-pane", Static)
        if row_index < 0 or row_index >= len(self._rows):
            pane.update("")
            return

        entry = self._rows[row_index]
        m = entry.model
        spec = m.spec
        rep = entry.report
        mem = rep.memory
        gpu = self.active_gpu
        total = mem.total_gb

        pane.border_title = f"Inspector: {m.display_name}"

        params = f"{spec.total_params_b:.2f}B"
        if spec.is_moe:
            params += f" ({spec.active_params_b:.2f}B active)"

        lines = [
            f"[bold #c0caf5]{spec.model_id}[/bold #c0caf5]",
            f"[#a9b1d6]{params} • {spec.attention_type} • {spec.num_layers} layers[/#a9b1d6]",
            "",
            "[bold #7dcfff]Memory Breakdown[/bold #7dcfff]",
        ]

        parts: list[tuple[str, float, str]] = [
            (f"Weights ({rep.quant})", mem.weights_gb, "#7dcfff"),
        ]
        if mem.kv_cache_gb > 0:
            parts.append(("KV-Cache", mem.kv_cache_gb, "#7aa2f7"))
        if mem.lora_adapters_gb + mem.gradients_gb + mem.optimizer_gb > 0:
            train_extra = mem.lora_adapters_gb + mem.gradients_gb + mem.optimizer_gb
            parts.append(("Grad + Opt", train_extra, "#bb9af7"))
        parts.append(("Activations", mem.activations_gb, "#e0af68"))
        parts.append(("CUDA Overhead", mem.overhead_gb, "#565f89"))

        for label, val, color in parts:
            share = val / total if total > 0 else 0.0
            lines.append(f"{label:<15} {val:5.2f} GB  {_bar_str(share, width=10, color=color)}")

        pct = entry.fit.utilization * 100.0
        total_color = "#f7768e" if entry.fit.status == "oom" else "#9ece6a"
        lines.extend(
            [
                "",
                f"[bold {total_color}]Total: {total:.2f} / {gpu.usable_vram_gb:g} GB ({pct:.0f}%)[/bold {total_color}]",
            ]
        )

        if entry.fit.status != "oom":
            limits = solve_fit_limits(rep, gpu)
            lines.extend(
                [
                    f"[#a9b1d6]Est. speed: ~{entry.fit.est_tok_s:.0f} tok/s[/#a9b1d6]",
                    "",
                    f"[bold #7dcfff]Limits on {gpu.name}[/bold #7dcfff]",
                    f"Max batch: [bold]{limits.max_batch_size}[/bold]  │  Max ctx: [bold]{limits.max_ctx:,}[/bold]",
                ]
            )
        else:
            lines.append("[bold #f7768e]Exceeds GPU VRAM — try a smaller model or 4-bit quant.[/bold #f7768e]")

        cmd = (
            f"ollama run {m.ollama_tag}"
            if (self.active_mode == "inference" and m.ollama_tag)
            else f"vramfit check {spec.model_id} --mode {self.active_mode} --ctx {rep.ctx}"
        )
        lines.extend(
            [
                "",
                "[bold #9ece6a]Quick command (Enter):[/bold #9ece6a]",
                f"[on #1a1b26] {cmd} [/on #1a1b26]",
            ]
        )
        pane.update("\n".join(lines))

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._update_inspector(event.cursor_row)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "search":
            self._search_query = event.value
            self._refresh_all()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "search":
            self.query_one("#model-table", DataTable).focus()

    def action_focus_search(self) -> None:
        self.query_one("#search", Input).focus()

    def action_blur_or_quit(self) -> None:
        search = self.query_one("#search", Input)
        if search.has_focus:
            self.query_one("#model-table", DataTable).focus()
        else:
            self.exit()

    def action_cycle_mode(self) -> None:
        self._mode_idx = (self._mode_idx + 1) % len(MODES)
        self._refresh_all()

    def action_cycle_quant(self) -> None:
        self._quant_idx = (self._quant_idx + 1) % len(QUANTS)
        self._refresh_all()

    def action_cycle_ctx(self) -> None:
        self._ctx_idx = (self._ctx_idx + 1) % len(CTX_STEPS)
        self._refresh_all()

    def action_cycle_family(self) -> None:
        self._family_idx = (self._family_idx + 1) % len(FAMILIES)
        self._refresh_all()

    def action_cycle_gpu(self) -> None:
        self._gpu_idx = (self._gpu_idx + 1) % len(self._gpu_list)
        self._refresh_all()

    def action_copy_command(self) -> None:
        table = self.query_one("#model-table", DataTable)
        idx = table.cursor_row
        if idx < 0 or idx >= len(self._rows):
            return
        entry = self._rows[idx]
        m = entry.model
        cmd = (
            f"ollama run {m.ollama_tag}"
            if (self.active_mode == "inference" and m.ollama_tag)
            else f"vramfit check {m.spec.model_id} --mode {self.active_mode} --ctx {entry.report.ctx}"
        )
        try:
            self.copy_to_clipboard(cmd)
            self.notify(f"Copied: {cmd}", title="Command Copied", timeout=3)
        except Exception:
            self.notify(cmd, title="Run Command", timeout=4)


def run_tui(gpu: GpuSpec | None = None, *, auto_detected: bool = False) -> None:
    """Launch the interactive vramfit Textual TUI."""
    if gpu is None:
        detected = detect_local_gpu()
        if detected is not None:
            gpu = detected
            auto_detected = True
    app = VramfitTUI(initial_gpu=gpu, auto_detected=auto_detected)
    app.run()
