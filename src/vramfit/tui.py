from __future__ import annotations

from dataclasses import dataclass

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, DataTable, Input, Static

from vramfit import __version__, estimate
from vramfit.catalog import OPEN_MODEL_CATALOG, SUPPORTED_FAMILIES
from vramfit.gpus import GPU_CATALOG, detect_local_gpu, resolve_gpu
from vramfit.hf_client import ModelConfigError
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


def _slim_bar(fraction: float, width: int = 24, color: str = "#89dceb") -> str:
    """Render a sleek thin horizontal progress bar (works cleanly in all terminals)."""
    clamped = max(0.0, min(1.0, fraction))
    filled = round(clamped * width)
    return f"[{color}]{'━' * filled}[/{color}][#313244]{'━' * (width - filled)}[/#313244]"


def _ctx_label(ctx: int) -> str:
    return f"{ctx // 1024}k" if ctx >= 1024 and ctx % 1024 == 0 else str(ctx)


class VramfitTUI(App[None]):
    """Posting/Harlequin-inspired Catppuccin Mocha TUI for vramfit."""

    TITLE = "vramfit"
    CSS = """
    Screen {
        background: #1e1e2e;
        color: #cdd6f4;
    }

    /* Top navigation bar */
    #header-bar {
        dock: top;
        height: 3;
        background: #181825;
        border-bottom: solid #313244;
        padding: 0 2;
        align-vertical: middle;
    }
    #brand {
        width: auto;
        padding: 1 2 0 0;
        color: #cdd6f4;
        text-style: bold;
    }
    .nav-tab {
        min-width: 12;
        height: 3;
        background: transparent;
        color: #9399b2;
        border: none;
        padding: 0 2;
        margin: 0 1 0 0;
    }
    .nav-tab:hover {
        color: #cdd6f4;
        background: #242438;
    }
    .nav-tab.-active {
        color: #cdd6f4;
        text-style: bold;
        border-bottom: heavy #b4befe;
        background: #242438;
    }
    #header-spacer {
        width: 1fr;
    }
    #gpu-pill {
        width: auto;
        height: 1;
        margin-top: 1;
        padding: 0 2;
        background: #262637;
        color: #cdd6f4;
    }

    /* Filter toolbar (Tab 1) */
    #filter-bar {
        height: 3;
        padding: 0 2;
        margin-top: 1;
        align-vertical: middle;
    }
    #search {
        width: 30;
        height: 3;
        background: #181825;
        border: solid #45475a;
        color: #cdd6f4;
        margin-right: 1;
    }
    #search:focus {
        border: solid #b4befe;
    }
    .pill-btn {
        min-width: 12;
        height: 3;
        background: #242438;
        color: #cdd6f4;
        border: solid #313244;
        margin-right: 1;
        padding: 0 1;
    }
    .pill-btn:hover {
        background: #313244;
        border: solid #b4befe;
    }

    /* Main two-column cards (Tab 1) */
    #pick-body {
        height: 1fr;
        padding: 1 2 0 2;
    }
    #list-card {
        width: 58%;
        height: 1fr;
        background: #181825;
        border: round #313244;
        padding: 0 1;
        margin-right: 2;
    }
    #list-card:focus-within {
        border: round #585b70;
    }
    #inspector-card {
        width: 42%;
        height: 1fr;
        background: #181825;
        border: round #313244;
        padding: 1 2;
    }
    #inspector-content {
        height: 1fr;
    }
    #copy-box {
        height: 3;
        background: #1e1e2e;
        border: solid #313244;
        padding: 0 1;
        align-vertical: middle;
        margin-top: 1;
    }
    #copy-cmd-text {
        width: 1fr;
        padding-top: 1;
        color: #a6e3a1;
    }
    #copy-btn {
        width: 10;
        min-width: 8;
        height: 1;
        background: #313244;
        color: #cdd6f4;
        border: none;
        margin-top: 1;
    }
    #copy-btn:hover {
        background: #b4befe;
        color: #11111b;
    }

    /* HF Check view (Tab 2) */
    #hf-view {
        height: 1fr;
        padding: 1 2;
    }
    #hf-input-row {
        height: 3;
        margin-bottom: 1;
    }
    #hf-input {
        width: 1fr;
        background: #181825;
        border: solid #45475a;
        color: #cdd6f4;
        margin-right: 1;
    }
    #hf-input:focus {
        border: solid #b4befe;
    }
    #hf-run-btn {
        width: 14;
        background: #b4befe;
        color: #11111b;
        border: none;
        text-style: bold;
    }
    #hf-result-card {
        height: 1fr;
        background: #181825;
        border: round #313244;
        padding: 1 2;
    }

    /* GPUs view (Tab 3) */
    #gpus-view {
        height: 1fr;
        padding: 1 2;
    }
    #gpus-card {
        height: 1fr;
        background: #181825;
        border: round #313244;
        padding: 0 1;
    }

    /* Tables */
    DataTable {
        height: 1fr;
        background: #181825;
    }
    DataTable > .datatable--header {
        background: #181825;
        color: #9399b2;
        text-style: bold;
    }
    DataTable > .datatable--cursor {
        background: #313244;
        color: #cdd6f4;
        text-style: bold;
    }
    DataTable > .datatable--even-row {
        background: #181825;
    }
    DataTable > .datatable--odd-row {
        background: #1b1b2b;
    }

    /* Bottom keycap bar */
    #bottom-bar {
        dock: bottom;
        height: 1;
        background: #181825;
        border-top: solid #313244;
        padding: 0 2;
        color: #9399b2;
    }

    .hidden {
        display: none;
    }
    """

    BINDINGS = [
        Binding("/", "focus_search", "Search", show=False),
        Binding("1", "tab_pick", "Pick", show=False),
        Binding("2", "tab_hf", "HF Check", show=False),
        Binding("3", "tab_gpus", "GPUs", show=False),
        Binding("m", "cycle_mode", "Mode", show=False),
        Binding("q", "cycle_quant", "Quant", show=False),
        Binding("c", "cycle_ctx", "Ctx", show=False),
        Binding("f", "cycle_family", "Family", show=False),
        Binding("g", "cycle_gpu", "GPU", show=False),
        Binding("enter", "primary_action", "Copy/Select", show=False),
        Binding("escape", "blur_or_quit", "Back/Quit", show=False),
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
        self._ctx_idx = 1  # 8192
        self._family_idx = 0
        self._active_tab = "pick"
        self._search_query = ""
        self._rows: list[_RowEntry] = []
        self._current_cmd = ""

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
        # Top Navigation Bar
        with Horizontal(id="header-bar"):
            yield Static(f"vramfit [dim]v{__version__}[/dim]", id="brand")
            yield Button("Pick Models", id="tab-pick", classes="nav-tab -active")
            yield Button("HF Check", id="tab-hf", classes="nav-tab")
            yield Button("GPUs", id="tab-gpus", classes="nav-tab")
            yield Static("", id="header-spacer")
            yield Static("", id="gpu-pill")

        # Tab 1: Pick Models
        with Vertical(id="pick-view"):
            with Horizontal(id="filter-bar"):
                yield Input(placeholder="Search models (qwen, 8b, coding)...", id="search")
                yield Button("", id="btn-family", classes="pill-btn")
                yield Button("", id="btn-mode", classes="pill-btn")
                yield Button("", id="btn-quant", classes="pill-btn")
                yield Button("", id="btn-ctx", classes="pill-btn")
            with Horizontal(id="pick-body"):
                with Vertical(id="list-card"):
                    yield DataTable(id="model-table", cursor_type="row", zebra_stripes=True)
                with Vertical(id="inspector-card"):
                    yield Static("", id="inspector-content")
                    with Horizontal(id="copy-box"):
                        yield Static("", id="copy-cmd-text")
                        yield Button("Copy", id="copy-btn")

        # Tab 2: HF Check
        with Vertical(id="hf-view", classes="hidden"):
            with Horizontal(id="hf-input-row"):
                yield Input(
                    placeholder="Enter any HF repo or URL (e.g. Qwen/Qwen3-8B or https://huggingface.co/...)",
                    id="hf-input",
                )
                yield Button("Estimate", id="hf-run-btn")
            with Vertical(id="hf-result-card"):
                yield Static(
                    "[#9399b2]Enter any Hugging Face model ID, URL, or short name (like [bold]qwen3:8b[/bold]) "
                    "and press [bold]Enter[/bold] to inspect its VRAM and limits on your active GPU.[/]",
                    id="hf-result",
                )

        # Tab 3: GPUs
        with Vertical(id="gpus-view", classes="hidden"):
            with Vertical(id="gpus-card"):
                yield DataTable(id="gpu-table", cursor_type="row", zebra_stripes=True)

        # Bottom shortcut keycap bar
        yield Static(
            "[#b4befe]\\[/][/] Search  "
            "[#b4befe]\\[m][/] Mode  "
            "[#b4befe]\\[q][/] Quant  "
            "[#b4befe]\\[c][/] Ctx  "
            "[#b4befe]\\[f][/] Family  "
            "[#b4befe]\\[g][/] GPU  "
            "[#b4befe]\\[1-3][/] Tabs  "
            "[#b4befe]\\[Enter][/] Copy  "
            "[#b4befe]\\[Esc][/] Quit",
            id="bottom-bar",
        )

    def on_mount(self) -> None:
        list_card = self.query_one("#list-card", Vertical)
        list_card.border_title = "Model List"
        inspector_card = self.query_one("#inspector-card", Vertical)
        inspector_card.border_title = "Inspector"
        gpus_card = self.query_one("#gpus-card", Vertical)
        gpus_card.border_title = f"Built-in GPUs ({len(GPU_CATALOG)}) — press Enter to select"

        model_table = self.query_one("#model-table", DataTable)
        model_table.add_columns("Model", "Status", "Quant", "VRAM", "Speed")

        gpu_table = self.query_one("#gpu-table", DataTable)
        gpu_table.add_columns("Key", "GPU Name", "VRAM", "Bandwidth", "FP16 TFLOPS", "Category")
        for g in GPU_CATALOG:
            vram_txt = (
                f"{g.vram_gb:g}G ({g.usable_vram_gb:g}G)"
                if g.usable_vram_gb != g.vram_gb
                else f"{g.vram_gb:g} GB"
            )
            gpu_table.add_row(
                Text(g.key, style="#89dceb"),
                g.name,
                vram_txt,
                f"{g.bandwidth_gb_s:g} GB/s",
                f"{g.fp16_tflops:g}",
                Text(g.category, style="#9399b2"),
            )

        self._refresh_all()
        model_table.focus()

    def _switch_tab(self, tab: str) -> None:
        self._active_tab = tab
        for name in ("pick", "hf", "gpus"):
            view = self.query_one(f"#{name}-view")
            btn = self.query_one(f"#tab-{name}", Button)
            if name == tab:
                view.remove_class("hidden")
                btn.add_class("-active")
            else:
                view.add_class("hidden")
                btn.remove_class("-active")

        if tab == "pick":
            self.query_one("#model-table", DataTable).focus()
        elif tab == "hf":
            self.query_one("#hf-input", Input).focus()
        elif tab == "gpus":
            self.query_one("#gpu-table", DataTable).focus()

    def _pick_auto_quant(self, model: CatalogModel) -> str:
        if self.active_mode == "qlora":
            return "nf4"
        if self.active_mode == "lora":
            return "bf16"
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
        auto_str = " • auto" if self._auto_detected_key == gpu.key else ""
        self.query_one("#gpu-pill", Static).update(
            f"[#a6e3a1]●[/] [bold]{gpu.name}[/bold][#9399b2]{auto_str}[/]"
        )

        fam_title = "All" if self.active_family == "all" else self.active_family.capitalize()
        self.query_one("#btn-family", Button).label = f"Family: {fam_title}"
        self.query_one("#btn-mode", Button).label = f"Mode: {self.active_mode.capitalize()}"
        self.query_one("#btn-quant", Button).label = f"Quant: {self.active_quant}"
        self.query_one("#btn-ctx", Button).label = f"Ctx: {_ctx_label(self.active_ctx)}"

        # Determine sweet spot model in inference mode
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
            vram_txt = f"{rep.total_gb:.1f} GB"
            speed_txt = "—" if fit.status == "oom" else f"~{fit.est_tok_s:.0f} t/s"

            if entry.is_sweet_spot:
                badge = Text(" Sweet Spot ", style="bold #11111b on #a6e3a1")
            elif fit.status == "fits":
                badge = Text(" Fits ", style="bold #11111b on #94e2d5")
            elif fit.status == "tight":
                badge = Text(" Tight ", style="bold #11111b on #f9e2af")
            else:
                badge = Text(" No Fit ", style="bold #11111b on #f38ba8")

            name_style = "#6c7086" if fit.status == "oom" else "#cdd6f4"
            table.add_row(
                Text(m.display_name, style=name_style),
                badge,
                Text(rep.quant, style="#b4befe" if fit.status != "oom" else "#6c7086"),
                Text(vram_txt, style="#f38ba8" if fit.status == "oom" else name_style),
                Text(speed_txt, style="#a6e3a1" if fit.status != "oom" else "#6c7086"),
            )

        if self._rows:
            table.move_cursor(row=0)
            self._update_inspector(0)
        else:
            self.query_one("#inspector-content", Static).update(
                "[#9399b2]No models match the current filter.[/]"
            )
            self._current_cmd = ""
            self.query_one("#copy-cmd-text", Static).update("")

    def _render_report_block(self, rep: EstimateReport, gpu: GpuSpec) -> str:
        spec = rep.spec
        mem = rep.memory
        fit = evaluate_gpu_fit(rep, gpu)
        total = mem.total_gb

        params = f"{spec.total_params_b:.2f}B"
        if spec.is_moe:
            params += f" ({spec.active_params_b:.2f}B active)"

        lines = [
            f"[bold #cdd6f4]{spec.model_id}[/bold #cdd6f4]",
            f"[#9399b2]{params} • {spec.attention_type} • {spec.num_layers} layers • {rep.quant} • {_ctx_label(rep.ctx)} ctx[/]",
            "",
            "[bold #9399b2]VRAM BREAKDOWN[/]",
        ]

        parts: list[tuple[str, float, str]] = [
            (f"Weights ({rep.quant})", mem.weights_gb, "#89dceb"),
        ]
        if mem.kv_cache_gb > 0:
            parts.append(("KV Cache", mem.kv_cache_gb, "#89b4fa"))
        if mem.lora_adapters_gb + mem.gradients_gb + mem.optimizer_gb > 0:
            train_extra = mem.lora_adapters_gb + mem.gradients_gb + mem.optimizer_gb
            parts.append(("LoRA + Opt", train_extra, "#cba6f7"))
        parts.append(("Activations", mem.activations_gb, "#f9e2af"))
        parts.append(("Overhead", mem.overhead_gb, "#6c7086"))

        for label, val, color in parts:
            share = val / total if total > 0 else 0.0
            lines.append(f"[#cdd6f4]{label:<16}[/] [bold]{val:5.2f} GB[/bold]")
            lines.append(_slim_bar(share, width=28, color=color))

        pct = fit.utilization * 100.0
        total_color = "#f38ba8" if fit.status == "oom" else "#a6e3a1"
        lines.extend(
            [
                "",
                f"[bold {total_color}]Total: {total:.2f} / {gpu.usable_vram_gb:g} GB ({pct:.0f}%)[/bold {total_color}]",
            ]
        )

        if fit.status != "oom":
            limits = solve_fit_limits(rep, gpu)
            lines.append(
                f"[#9399b2]Max ctx: [bold #cdd6f4]{limits.max_ctx:,}[/]  │  "
                f"Max batch: [bold #cdd6f4]{limits.max_batch_size}[/]  │  "
                f"Speed: [bold #a6e3a1]~{fit.est_tok_s:.0f} t/s[/][/]"
            )
        else:
            lines.append("[bold #f38ba8]Exceeds GPU VRAM — try 4-bit quant or a smaller model.[/]")
        return "\n".join(lines)

    def _update_inspector(self, row_index: int) -> None:
        if row_index < 0 or row_index >= len(self._rows):
            return
        entry = self._rows[row_index]
        m = entry.model
        rep = entry.report
        gpu = self.active_gpu

        self.query_one("#inspector-content", Static).update(
            self._render_report_block(rep, gpu)
        )
        cmd = (
            f"ollama run {m.ollama_tag}"
            if (self.active_mode == "inference" and m.ollama_tag)
            else f"vramfit check {m.spec.model_id} --mode {self.active_mode} --ctx {rep.ctx}"
        )
        self._current_cmd = cmd
        self.query_one("#copy-cmd-text", Static).update(f"$ {cmd}")

    def _run_hf_check(self) -> None:
        query = self.query_one("#hf-input", Input).value.strip()
        out = self.query_one("#hf-result", Static)
        if not query:
            return
        quant_arg = None if self.active_quant == "auto" else self.active_quant
        try:
            rep = estimate(
                query,
                mode=self.active_mode,
                quant=quant_arg,
                ctx=self.active_ctx,
                gpu=self.active_gpu,
            )
        except (ModelConfigError, ValueError) as exc:
            out.update(f"[bold #f38ba8]Error:[/] {exc}")
            return
        out.update(self._render_report_block(rep, self.active_gpu))

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "model-table":
            self._update_inspector(event.cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "gpu-table":
            idx = event.cursor_row
            if 0 <= idx < len(GPU_CATALOG):
                picked_gpu = GPU_CATALOG[idx]
                existing = next((i for i, g in enumerate(self._gpu_list) if g.key == picked_gpu.key), None)
                if existing is not None:
                    self._gpu_idx = existing
                else:
                    self._gpu_list.insert(0, picked_gpu)
                    self._gpu_idx = 0
                self._refresh_all()
                self.notify(f"Switched GPU to {picked_gpu.name}", timeout=2)
                self._switch_tab("pick")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "tab-pick":
            self._switch_tab("pick")
        elif bid == "tab-hf":
            self._switch_tab("hf")
        elif bid == "tab-gpus":
            self._switch_tab("gpus")
        elif bid == "btn-family":
            self.action_cycle_family()
        elif bid == "btn-mode":
            self.action_cycle_mode()
        elif bid == "btn-quant":
            self.action_cycle_quant()
        elif bid == "btn-ctx":
            self.action_cycle_ctx()
        elif bid == "copy-btn":
            self._copy_current_command()
        elif bid == "hf-run-btn":
            self._run_hf_check()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "search":
            self._search_query = event.value
            self._refresh_all()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "search":
            self.query_one("#model-table", DataTable).focus()
        elif event.input.id == "hf-input":
            self._run_hf_check()

    def _copy_current_command(self) -> None:
        if not self._current_cmd:
            return
        try:
            self.copy_to_clipboard(self._current_cmd)
            self.notify(f"Copied: {self._current_cmd}", title="Copied", timeout=3)
        except Exception:
            self.notify(self._current_cmd, title="Run Command", timeout=4)

    def action_tab_pick(self) -> None:
        self._switch_tab("pick")

    def action_tab_hf(self) -> None:
        self._switch_tab("hf")

    def action_tab_gpus(self) -> None:
        self._switch_tab("gpus")

    def action_focus_search(self) -> None:
        if self._active_tab != "pick":
            self._switch_tab("pick")
        self.query_one("#search", Input).focus()

    def action_blur_or_quit(self) -> None:
        focused = self.focused
        if isinstance(focused, Input):
            if self._active_tab == "pick":
                self.query_one("#model-table", DataTable).focus()
            else:
                self._switch_tab("pick")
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

    def action_primary_action(self) -> None:
        if self._active_tab == "pick":
            self._copy_current_command()
        elif self._active_tab == "hf":
            self._run_hf_check()


def run_tui(gpu: GpuSpec | None = None, *, auto_detected: bool = False) -> None:
    """Launch the interactive vramfit Textual TUI."""
    if gpu is None:
        detected = detect_local_gpu()
        if detected is not None:
            gpu = detected
            auto_detected = True
    app = VramfitTUI(initial_gpu=gpu, auto_detected=auto_detected)
    app.run()
