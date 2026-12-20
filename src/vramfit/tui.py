from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import dataclass

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Input, Static

from vramfit.catalog import OPEN_MODEL_CATALOG, SUPPORTED_FAMILIES, find_catalog_model
from vramfit.gpus import GPU_CATALOG, detect_local_gpu, resolve_gpu
from vramfit.hf_client import (
    ModelConfigError,
    load_model_spec,
    load_saved_custom_specs,
    normalize_hf_model_id,
    save_custom_specs,
)
from vramfit.memory import estimate_memory
from vramfit.models import CatalogModel, EstimateReport, GpuFitResult, GpuSpec
from vramfit.perf import evaluate_gpu_fit
from vramfit.recommender import recommend_models
from vramfit.solver import solve_fit_limits

MODES = ("inference", "qlora", "lora", "full")
QUANTS = ("auto", "q4_k_m", "q6_k", "int8", "bf16")
CTX_STEPS = (4096, 8192, 16384, 32768)
TOKEN_BUDGETS = (1_000_000, 10_000_000, 100_000_000, 1_000_000_000)
FAMILIES = ("all", *SUPPORTED_FAMILIES)


@dataclass(frozen=True)
class _RowEntry:
    model: CatalogModel
    report: EstimateReport
    fit: GpuFitResult
    is_sweet_spot: bool


def _lerp_color(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> str:
    t = max(0.0, min(1.0, t))
    r = round(c1[0] + (c2[0] - c1[0]) * t)
    g = round(c1[1] + (c2[1] - c1[1]) * t)
    b = round(c1[2] + (c2[2] - c1[2]) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def _gradient_bar_text(
    fraction: float,
    width: int,
    stops: list[tuple[int, int, int]],
    *,
    empty_color: str = "#2a3044",
) -> Text:
    """Build a smooth per-character RGB gradient bar (btop aesthetic)."""
    clamped = max(0.0, min(1.0, fraction))
    filled = round(clamped * width)
    bar = Text()
    bar.append("[", style="#565f89")
    for i in range(width):
        if i < filled:
            pos = i / max(1, width - 1)
            seg_pos = pos * (len(stops) - 1)
            idx = min(len(stops) - 2, int(seg_pos))
            local_t = seg_pos - idx
            color = _lerp_color(stops[idx], stops[idx + 1], local_t)
            bar.append("█", style=color)
        else:
            bar.append("█", style=empty_color)
    bar.append("]", style="#565f89")
    return bar


def _solid_mini_bar(fraction: float, status: str, width: int = 8) -> Text:
    """Compact colored VRAM mini-bar inside the Models table."""
    clamped = max(0.0, min(1.0, fraction))
    filled = max(1, round(clamped * width)) if fraction > 0 else 0
    if status == "oom":
        color = "#f7768e"
    elif status == "tight":
        color = "#e0af68"
    else:
        color = "#3dd68c"

    bar = Text()
    bar.append("[", style="#565f89")
    bar.append("█" * filled, style=color)
    bar.append("█" * (width - filled), style="#2a3044")
    bar.append("]", style="#565f89")
    return bar


def _ctx_label(ctx: int) -> str:
    return f"{ctx // 1024}k" if ctx >= 1024 and ctx % 1024 == 0 else str(ctx)


def _tokens_label(tokens: int) -> str:
    if tokens >= 1_000_000_000:
        return f"{tokens // 1_000_000_000}B"
    if tokens >= 1_000_000:
        return f"{tokens // 1_000_000}M"
    return f"{tokens // 1_000}K"


def _hours_label(hours: float) -> str:
    if hours < 1.0:
        return f"~{max(1, round(hours * 60))}m"
    if hours < 24.0:
        return f"~{hours:.1f}h"
    return f"~{hours / 24.0:.1f}d"


def _copy_to_system_clipboard(text: str) -> bool:
    """Copy text to the native OS clipboard (Windows clip, macOS pbcopy, Linux wl-copy/xclip)."""
    system = platform.system()
    try:
        if system == "Windows":
            proc = subprocess.run(
                ["clip"],
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            return proc.returncode == 0
        if system == "Darwin" and shutil.which("pbcopy"):
            proc = subprocess.run(
                ["pbcopy"],
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            return proc.returncode == 0
        for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-b", "-i"]):
            if shutil.which(cmd[0]):
                proc = subprocess.run(
                    cmd,
                    input=text.encode("utf-8"),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                    check=False,
                )
                return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    return False


class GpuPickerModal(ModalScreen[GpuSpec | None]):
    """btop-styled searchable overlay listing all 39 built-in GPUs."""

    CSS = """
    GpuPickerModal {
        align: center middle;
        background: rgba(10, 12, 20, 0.78);
    }
    #gpu-modal-box {
        width: 82%;
        max-width: 96;
        height: 82%;
        background: #0f111a;
        border: round #56d4dd;
        border-title-color: #56d4dd;
        border-title-style: bold;
        padding: 0 1;
    }
    #gpu-search {
        height: 3;
        background: #161925;
        border: solid #3b4261;
        color: #c0caf5;
        margin-bottom: 0;
    }
    #gpu-search:focus {
        border: solid #56d4dd;
    }
    #gpu-modal-table {
        height: 1fr;
        background: #0f111a;
    }
    #gpu-modal-hint {
        height: 1;
        color: #7982a9;
        padding: 0 1;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False),
    ]

    def __init__(self, current_gpu: GpuSpec) -> None:
        super().__init__()
        self._current_gpu = current_gpu
        self._filtered: list[GpuSpec] = list(GPU_CATALOG)

    def compose(self) -> ComposeResult:
        with Vertical(id="gpu-modal-box"):
            yield Input(
                placeholder=f"Search {len(GPU_CATALOG)} GPUs (e.g. 4060, 4090, mac, amd, h100)...",
                id="gpu-search",
            )
            yield DataTable(id="gpu-modal-table", cursor_type="row", zebra_stripes=False)
            yield Static(
                "[bold #56d4dd]\\[↑/↓][/] Navigate  "
                "[bold #56d4dd]\\[Enter][/] Select GPU  "
                "[bold #56d4dd]\\[Esc][/] Close",
                id="gpu-modal-hint",
            )

    def on_mount(self) -> None:
        self.query_one("#gpu-modal-box", Vertical).border_title = (
            f"Select GPU ({len(GPU_CATALOG)} profiles)"
        )
        table = self.query_one("#gpu-modal-table", DataTable)
        table.add_columns("KEY", "GPU NAME", "VRAM", "BW", "TFLOPS", "CATEGORY")
        self._populate("")
        table.focus()

    def _populate(self, query: str) -> None:
        q = query.strip().lower()
        if q:
            tokens = q.split()
            self._filtered = [
                g
                for g in GPU_CATALOG
                if all(
                    tok in f"{g.key} {g.name} {g.category} {' '.join(g.aliases)}".lower()
                    for tok in tokens
                )
            ]
        else:
            self._filtered = list(GPU_CATALOG)

        table = self.query_one("#gpu-modal-table", DataTable)
        table.clear()
        current_idx = 0
        for idx, g in enumerate(self._filtered):
            if g.key == self._current_gpu.key:
                current_idx = idx
            vram_txt = (
                f"{g.vram_gb:g}G ({g.usable_vram_gb:g}G)"
                if g.usable_vram_gb != g.vram_gb
                else f"{g.vram_gb:g} GB"
            )
            marker = "● " if g.key == self._current_gpu.key else "  "
            table.add_row(
                Text(marker + g.key, style="bold #3dd68c" if g.key == self._current_gpu.key else "#56d4dd"),
                g.name,
                vram_txt,
                f"{g.bandwidth_gb_s:g} GB/s",
                f"{g.fp16_tflops:g}",
                Text(g.category, style="#7982a9"),
            )
        if self._filtered:
            table.move_cursor(row=current_idx)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "gpu-search":
            self._populate(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "gpu-search":
            if len(self._filtered) == 1:
                self.dismiss(self._filtered[0])
            else:
                self.query_one("#gpu-modal-table", DataTable).focus()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "gpu-modal-table":
            idx = event.cursor_row
            if 0 <= idx < len(self._filtered):
                self.dismiss(self._filtered[idx])

    def action_cancel(self) -> None:
        self.dismiss(None)


class HfUrlModal(ModalScreen[CatalogModel | None]):
    """btop-styled modal to load ANY Hugging Face repo ID or URL into the dashboard."""

    CSS = """
    HfUrlModal {
        align: center middle;
        background: rgba(10, 12, 20, 0.78);
    }
    #hf-modal-box {
        width: 78%;
        max-width: 88;
        height: 10;
        background: #0f111a;
        border: round #56d4dd;
        border-title-color: #56d4dd;
        border-title-style: bold;
        padding: 1 2;
    }
    #hf-url-input {
        height: 3;
        background: #161925;
        border: solid #56d4dd;
        color: #c0caf5;
    }
    #hf-modal-status {
        height: 2;
        margin-top: 1;
        color: #7982a9;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False),
    ]

    def compose(self) -> ComposeResult:
        with Vertical(id="hf-modal-box"):
            yield Input(
                placeholder="Paste HF URL or repo (e.g. https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct)",
                id="hf-url-input",
            )
            yield Static(
                "[bold #56d4dd]\\[Enter][/] Fetch config.json (~2 KB) and add to dashboard   "
                "[bold #56d4dd]\\[Esc][/] Cancel",
                id="hf-modal-status",
            )

    def on_mount(self) -> None:
        self.query_one("#hf-modal-box", Vertical).border_title = "Add Model from Hugging Face URL"
        self.query_one("#hf-url-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "hf-url-input":
            return
        raw = event.value.strip()
        if not raw:
            self.dismiss(None)
            return

        status = self.query_one("#hf-modal-status", Static)
        normalized = normalize_hf_model_id(raw)
        existing = find_catalog_model(normalized)
        if existing is not None:
            self.dismiss(existing)
            return

        status.update(f"[#56d4dd]Fetching config.json for {normalized}...[/]")
        try:
            spec = load_model_spec(normalized)
        except ModelConfigError as exc:
            status.update(f"[bold #f7768e]Error:[/] {exc}")
            return

        short_name = spec.model_id.split("/")[-1]
        if len(short_name) > 24:
            short_name = short_name[:22] + "…"
        custom = CatalogModel(
            spec=spec,
            family="hf",
            display_name=short_name,
            quality_score=99.0,  # Keep user-added HF model pinned near the top
            tasks=("general", "chat", "coding", "reasoning"),
            ollama_tag="",
        )
        self.dismiss(custom)

    def action_cancel(self) -> None:
        self.dismiss(None)


# btop-style RGB gradient palettes
GRAD_VRAM_MAIN = [(61, 214, 140), (185, 216, 95), (235, 180, 75), (242, 118, 92)]
GRAD_WEIGHTS = [(61, 214, 140), (170, 212, 95), (232, 185, 78)]
GRAD_KV = [(86, 212, 221), (95, 155, 245)]
GRAD_ACT = [(61, 214, 175), (86, 212, 221)]
GRAD_OVERHEAD = [(187, 154, 247), (224, 175, 104)]


class VramfitTUI(App[None]):
    """btop-inspired dense dashboard TUI with smooth gradient VRAM bars."""

    TITLE = "vramfit"
    CSS = """
    Screen {
        background: #0f111a;
        color: #c0caf5;
    }

    /* Top GPU Telemetry + Gradient VRAM Bar */
    #gpu-box {
        dock: top;
        height: 3;
        background: #0f111a;
        border: round #3b4261;
        border-title-color: #56d4dd;
        border-title-style: bold;
        border-subtitle-color: #c0caf5;
        margin: 0 1;
        padding: 0 2;
    }
    #gpu-vram-line {
        height: 1;
        width: 1fr;
    }

    /* Main Split Area */
    #main-split {
        height: 1fr;
        margin: 0 1;
    }

    /* Left Panel: Models Table */
    #models-box {
        width: 63%;
        height: 1fr;
        background: #0f111a;
        border: round #3b4261;
        border-title-color: #56d4dd;
        border-title-style: bold;
        padding: 0 1;
        margin-right: 1;
    }
    #models-box:focus-within {
        border: round #56d4dd;
    }
    #search-input {
        height: 3;
        background: #161925;
        border: solid #56d4dd;
        color: #c0caf5;
        margin-bottom: 0;
    }
    .hidden {
        display: none;
    }

    DataTable {
        height: 1fr;
        background: #0f111a;
        overflow-x: hidden;
        scrollbar-size-vertical: 1;
        scrollbar-size-horizontal: 0;
        scrollbar-background: #0f111a;
        scrollbar-color: #3b4261;
        scrollbar-color-hover: #56d4dd;
        scrollbar-color-active: #56d4dd;
    }
    DataTable > .datatable--header {
        background: #0f111a;
        color: #a9b1d6;
        text-style: bold;
    }
    DataTable > .datatable--cursor {
        background: #16362b;
        color: #ffffff;
        text-style: bold;
    }

    /* Right Column: Stacked VRAM Breakdown + Limits & Run */
    #right-col {
        width: 37%;
        height: 1fr;
    }
    #breakdown-box {
        height: 1fr;
        background: #0f111a;
        border: round #3b4261;
        border-title-color: #bb9af7;
        border-title-style: bold;
        padding: 0 2;
        margin-bottom: 0;
    }
    #limits-box {
        height: 7;
        background: #0f111a;
        border: round #3b4261;
        border-title-color: #3dd68c;
        border-title-style: bold;
        padding: 0 2;
    }
    #limits-info {
        height: 2;
        margin-top: 0;
    }
    #cmd-box {
        height: 3;
        background: #132a22;
        color: #3dd68c;
        padding: 1 2;
        text-style: bold;
    }

    /* Bottom Keybind Strip */
    #keybar {
        dock: bottom;
        height: 1;
        background: #0f111a;
        color: #a9b1d6;
        padding: 0 2;
    }
    """

    BINDINGS = [
        Binding("/", "toggle_search", "Search", show=False),
        Binding("h", "open_hf_modal", "HF URL", show=False),
        Binding("m", "cycle_mode", "Mode", show=False),
        Binding("q", "cycle_quant", "Quant", show=False),
        Binding("c", "cycle_ctx", "Ctx", show=False),
        Binding("t", "cycle_tokens", "Tokens", show=False),
        Binding("f", "cycle_family", "Family", show=False),
        Binding("g", "open_gpu_picker", "GPUs", show=False),
        Binding("enter", "copy_command", "Copy", show=False),
        Binding("escape", "close_search_or_quit", "Quit", show=False),
    ]

    # Russian (ЙЦУКЕН) physical key fallback so hotkeys work without switching layout
    _RU_HOTKEYS: dict[str, str] = {
        "ь": "cycle_mode",      # m
        "й": "cycle_quant",     # q
        "с": "cycle_ctx",       # c
        "е": "cycle_tokens",    # t
        "а": "cycle_family",    # f
        "п": "open_gpu_picker", # g
        "р": "open_hf_modal",   # h
        ".": "toggle_search",   # / (Windows RU layout key next to Right Shift)
    }

    def __init__(self, initial_gpu: GpuSpec | None = None, auto_detected: bool = False) -> None:
        super().__init__()
        self._active_gpu: GpuSpec = initial_gpu or resolve_gpu("rtx4090")
        self._auto_detected_key = initial_gpu.key if (initial_gpu and auto_detected) else None
        self._mode_idx = 0
        self._quant_idx = 0
        self._ctx_idx = 1  # 8192
        self._tokens_idx = 1  # 10M tokens
        self._family_idx = 0
        self._search_query = ""
        self._custom_models: list[CatalogModel] = []
        for spec in load_saved_custom_specs():
            short_name = spec.model_id.split("/")[-1]
            if len(short_name) > 24:
                short_name = short_name[:22] + "…"
            self._custom_models.append(
                CatalogModel(
                    spec=spec,
                    family="hf",
                    display_name=short_name,
                    quality_score=99.0,
                    tasks=("general", "chat", "coding", "reasoning"),
                    ollama_tag="",
                )
            )
        self._rows: list[_RowEntry] = []
        self._current_cmd = ""

    @property
    def active_gpu(self) -> GpuSpec:
        return self._active_gpu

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
    def active_tokens(self) -> int:
        return TOKEN_BUDGETS[self._tokens_idx]

    @property
    def active_family(self) -> str:
        return FAMILIES[self._family_idx]

    def compose(self) -> ComposeResult:
        with Vertical(id="gpu-box"):
            yield Static("", id="gpu-vram-line")

        with Horizontal(id="main-split"):
            with Vertical(id="models-box"):
                yield Input(
                    placeholder="Filter models (qwen, 8b, coding) — Enter to apply, Esc to clear",
                    id="search-input",
                    classes="hidden",
                )
                yield DataTable(id="model-table", cursor_type="row", zebra_stripes=False)

            with Vertical(id="right-col"):
                with Vertical(id="breakdown-box"):
                    yield Static("", id="breakdown-content")
                with Vertical(id="limits-box"):
                    yield Static("", id="limits-info")
                    yield Static("", id="cmd-box")

        yield Static(
            "[bold #56d4dd]\\[m][/] Mode  "
            "[bold #56d4dd]\\[q][/] Quant  "
            "[bold #56d4dd]\\[c][/] Ctx  "
            "[bold #56d4dd]\\[t][/] Tokens  "
            "[bold #56d4dd]\\[g][/] GPUs  "
            "[bold #56d4dd]\\[h][/] HF URL  "
            "[bold #56d4dd]\\[/][/] Search  "
            "[bold #56d4dd]\\[Enter][/] Copy  "
            "[bold #56d4dd]\\[Esc][/] Quit",
            id="keybar",
        )

    def on_mount(self) -> None:
        self.query_one("#breakdown-box", Vertical).border_title = "VRAM Breakdown"
        self.query_one("#limits-box", Vertical).border_title = "Limits & Run"

        table = self.query_one("#model-table", DataTable)
        table.add_columns("MODEL", "QUANT", "VRAM", "SPEED", "STATUS")
        self._refresh_all()
        table.focus()

    def _pick_auto_quant(self, model: CatalogModel) -> str:
        if self.active_mode == "qlora":
            return "nf4"
        if self.active_mode in ("lora", "full"):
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
        gpu_box = self.query_one("#gpu-box", Vertical)
        gpu_box.border_title = (
            f"GPU: {gpu.name} • {gpu.bandwidth_gb_s:g} GB/s • {gpu.fp16_tflops:g} TFLOPS{auto_str}"
        )
        fam_str = f" | Fam: {self.active_family}" if self.active_family != "all" else ""
        tok_str = (
            f" | Tok: {_tokens_label(self.active_tokens)}"
            if self.active_mode != "inference"
            else ""
        )
        gpu_box.border_subtitle = (
            f"Mode: {self.active_mode.upper()} | Quant: {self.active_quant.upper()} | "
            f"Ctx: {_ctx_label(self.active_ctx)}{tok_str}{fam_str}"
        )

        # Sweet spot calculation in inference mode
        sweet_id: str | None = None
        if self.active_mode == "inference":
            fam_arg = None if self.active_family == "all" else self.active_family
            recs = recommend_models(gpu, family=fam_arg, min_ctx=min(self.active_ctx, 8192))
            if recs:
                sweet_id = recs[0].model.spec.model_id

        q_text = self._search_query.strip().lower()
        entries: list[_RowEntry] = []
        all_models = [*self._custom_models, *OPEN_MODEL_CATALOG]
        for m in all_models:
            if self.active_family != "all" and m.family not in (self.active_family, "hf"):
                continue
            if q_text:
                haystack = f"{m.display_name} {m.spec.model_id} {m.family} {' '.join(m.tasks)}".lower()
                if not all(tok in haystack for tok in q_text.split()):
                    continue

            quant = self._pick_auto_quant(m) if self.active_quant == "auto" else self.active_quant
            ctx = min(self.active_ctx, m.spec.max_position_embeddings)
            rep = estimate_memory(m.spec, mode=self.active_mode, quant=quant, ctx=ctx)
            tok_budget = self.active_tokens if self.active_mode != "inference" else None
            fit = evaluate_gpu_fit(rep, gpu, tokens=tok_budget)
            entries.append(
                _RowEntry(
                    model=m,
                    report=rep,
                    fit=fit,
                    is_sweet_spot=(m.spec.model_id == sweet_id),
                )
            )

        # Sort: User-added HF models first, then Sweet Spot, then Fits/Tight by quality desc, then OOM
        def _sort_key(e: _RowEntry) -> tuple:
            if e.model.family == "hf":
                return (-1, 0.0)
            if e.is_sweet_spot:
                return (0, -e.model.quality_score)
            if e.fit.status in ("fits", "tight"):
                return (1, -e.model.quality_score)
            return (2, e.report.total_gb)

        entries.sort(key=_sort_key)
        self._rows = entries

        models_box = self.query_one("#models-box", Vertical)
        title = f"Models ({len(entries)})"
        if q_text:
            title += f" — filter: {q_text}"
        models_box.border_title = title

        table = self.query_one("#model-table", DataTable)
        table.clear()
        for entry in entries:
            m = entry.model
            rep = entry.report
            fit = entry.fit
            pct = fit.utilization * 100.0

            vram_cell = _solid_mini_bar(fit.utilization, fit.status, width=7)
            vram_cell.append(f" {pct:3.0f}%", style="#f7768e" if fit.status == "oom" else "#c0caf5")

            if fit.status == "oom":
                speed_txt = "—"
            elif fit.train_hours is not None:
                speed_txt = f"{_hours_label(fit.train_hours)}"
            else:
                speed_txt = f"~{fit.est_tok_s:.0f} t/s"
            if entry.is_sweet_spot:
                status_cell = Text("★ Sweet Spot", style="bold #3dd68c")
            elif fit.status == "fits":
                status_cell = Text("Fits", style="#3dd68c")
            elif fit.status == "tight":
                status_cell = Text("Tight", style="#e0af68")
            else:
                status_cell = Text("OOM", style="#f7768e")

            name_style = "#6c7086" if fit.status == "oom" else "#c0caf5"
            table.add_row(
                Text(m.display_name, style=name_style),
                Text(rep.quant.upper(), style="#a9b1d6" if fit.status != "oom" else "#565f89"),
                vram_cell,
                Text(speed_txt, style="#c0caf5" if fit.status != "oom" else "#565f89"),
                status_cell,
            )

        if self._rows:
            table.move_cursor(row=0)
            self._update_selected(0)
        else:
            self._update_empty()

    def _update_empty(self) -> None:
        gpu = self.active_gpu
        line = Text("VRAM  ", style="#9aa5ce")
        line.append_text(_gradient_bar_text(0.0, 40, GRAD_VRAM_MAIN))
        line.append(f"  0% (0.0 / {gpu.usable_vram_gb:g} GB)", style="#a9b1d6")
        self.query_one("#gpu-vram-line", Static).update(line)
        self.query_one("#breakdown-content", Static).update("[dim]No models match filter.[/dim]")
        self.query_one("#limits-info", Static).update("")
        self.query_one("#cmd-box", Static).update("")
        self._current_cmd = ""

    def _update_selected(self, row_index: int) -> None:
        if row_index < 0 or row_index >= len(self._rows):
            return
        entry = self._rows[row_index]
        m = entry.model
        rep = entry.report
        mem = rep.memory
        fit = entry.fit
        gpu = self.active_gpu
        total = mem.total_gb

        # 1. Update top full-width gradient VRAM bar
        bar_width = max(24, min(68, (self.size.width or 100) - 36))
        top_line = Text("VRAM  ", style="#9aa5ce")
        top_line.append_text(_gradient_bar_text(fit.utilization, bar_width, GRAD_VRAM_MAIN))
        pct = fit.utilization * 100.0
        pct_style = "bold #f7768e" if fit.status == "oom" else "bold #c0caf5"
        top_line.append(f"  {pct:.0f}% ({total:.1f} / {gpu.usable_vram_gb:g} GB)", style=pct_style)
        self.query_one("#gpu-vram-line", Static).update(top_line)

        # 2. Update right-top VRAM Breakdown panel
        bd = Text()
        rows: list[tuple[str, float, list[tuple[int, int, int]]]] = [
            ("Weights", mem.weights_gb, GRAD_WEIGHTS),
        ]
        if mem.kv_cache_gb > 0:
            rows.append(("KV-Cache", mem.kv_cache_gb, GRAD_KV))
        if mem.lora_adapters_gb + mem.gradients_gb + mem.optimizer_gb > 0:
            rows.append(
                ("LoRA+Opt", mem.lora_adapters_gb + mem.gradients_gb + mem.optimizer_gb, GRAD_KV)
            )
        rows.append(("Activations", mem.activations_gb, GRAD_ACT))
        rows.append(("Overhead", mem.overhead_gb, GRAD_OVERHEAD))

        for label, val, grad in rows:
            share = val / total if total > 0 else 0.0
            bd.append(f"{label:<12} ", style="#c0caf5")
            bd.append_text(_gradient_bar_text(share, 14, grad))
            bd.append(f"  {val:4.1f}G\n", style="bold #c0caf5")

        bd.append("─" * 34 + "\n", style="#3b4261")
        tot_color = "#f7768e" if fit.status == "oom" else "#c0caf5"
        bd.append(f"Total Allocated: {total:.1f} GB / {gpu.usable_vram_gb:g} GB\n", style=f"bold {tot_color}")
        bd.append(
            f"{m.spec.total_params_b:.2f}B • {m.spec.attention_type} • {m.spec.num_layers} layers",
            style="#7982a9",
        )
        self.query_one("#breakdown-content", Static).update(bd)

        # 3. Update right-bottom Limits & Run panel
        if fit.status != "oom":
            limits = solve_fit_limits(rep, gpu)
            if fit.train_hours is not None:
                tok_lbl = _tokens_label(self.active_tokens)
                lim_text = (
                    f"Max batch: [bold #ffffff]{limits.max_batch_size}[/] | "
                    f"Max ctx: [bold #ffffff]{limits.max_ctx:,}[/]\n"
                    f"Train [bold #e0af68]{tok_lbl} tok[/]: [bold #3dd68c]{_hours_label(fit.train_hours)}[/] "
                    f"([#a9b1d6]~{fit.est_tok_s:.0f} t/s[/])"
                )
            else:
                lim_text = (
                    f"Max batch: [bold #ffffff]{limits.max_batch_size}[/] | "
                    f"Max ctx: [bold #ffffff]{limits.max_ctx:,}[/]\n"
                    f"[#7982a9]Run command (Enter to copy):[/]"
                )
        else:
            lim_text = (
                "[bold #f7768e]Exceeds GPU VRAM[/] — try 4-bit or smaller model\n"
                "[#7982a9]Command (Enter to copy):[/]"
            )
        self.query_one("#limits-info", Static).update(lim_text)

        if self.active_mode == "inference" and m.ollama_tag:
            cmd = f"ollama run {m.ollama_tag}"
        else:
            tok_flag = f" -t {_tokens_label(self.active_tokens)}" if self.active_mode != "inference" else ""
            mode_flag = f" -m {self.active_mode}" if self.active_mode != "inference" else ""
            cmd = f"vramfit {m.spec.model_id}{mode_flag} --ctx {rep.ctx}{tok_flag}"
        self._current_cmd = cmd
        max_cmd_chars = max(24, int((self.size.width or 100) * 0.36) - 6)
        display_cmd = cmd if len(cmd) <= max_cmd_chars else cmd[: max_cmd_chars - 1] + "…"
        self.query_one("#cmd-box", Static).update(f"$ {display_cmd}")

    def on_key(self, event: events.Key) -> None:
        """Support hotkeys on Russian keyboard layout when not typing in an Input."""
        if isinstance(self.focused, Input):
            return
        ch = (event.character or "").lower()
        action = self._RU_HOTKEYS.get(ch)
        if action:
            event.prevent_default()
            getattr(self, f"action_{action}")()

    def on_resize(self) -> None:
        table = self.query_one("#model-table", DataTable)
        if self._rows and 0 <= table.cursor_row < len(self._rows):
            self._update_selected(table.cursor_row)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._update_selected(event.cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        # DataTable consumes Enter and emits RowSelected — trigger copy here
        self._update_selected(event.cursor_row)
        self.action_copy_command()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "search-input":
            self._search_query = event.value
            self._refresh_all()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "search-input":
            event.input.add_class("hidden")
            self.query_one("#model-table", DataTable).focus()

    def action_toggle_search(self) -> None:
        search = self.query_one("#search-input", Input)
        search.remove_class("hidden")
        search.focus()

    def action_close_search_or_quit(self) -> None:
        search = self.query_one("#search-input", Input)
        if not search.has_class("hidden") or self._search_query:
            self._search_query = ""
            search.value = ""
            search.add_class("hidden")
            self._refresh_all()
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

    def action_cycle_tokens(self) -> None:
        self._tokens_idx = (self._tokens_idx + 1) % len(TOKEN_BUDGETS)
        if self.active_mode == "inference":
            self._mode_idx = 1  # jump to QLoRA if user presses 't'
        self._refresh_all()

    def action_cycle_family(self) -> None:
        self._family_idx = (self._family_idx + 1) % len(FAMILIES)
        self._refresh_all()

    def action_open_gpu_picker(self) -> None:
        def _on_picked(selected: GpuSpec | None) -> None:
            if selected is not None:
                self._active_gpu = selected
                self._refresh_all()
                self.notify(f"GPU switched to {selected.name}", timeout=2)

        self.push_screen(GpuPickerModal(self.active_gpu), _on_picked)

    def action_open_hf_modal(self) -> None:
        def _on_loaded(model: CatalogModel | None) -> None:
            if model is None:
                return
            if model.family == "hf" and all(
                m.spec.model_id != model.spec.model_id for m in self._custom_models
            ):
                self._custom_models.insert(0, model)
                save_custom_specs([m.spec for m in self._custom_models])
            self._search_query = ""
            self._family_idx = 0
            self._refresh_all()
            # Focus the newly loaded model row
            table = self.query_one("#model-table", DataTable)
            for idx, entry in enumerate(self._rows):
                if entry.model.spec.model_id == model.spec.model_id:
                    table.move_cursor(row=idx)
                    self._update_selected(idx)
                    break
            self.notify(f"Loaded {model.spec.model_id}", title="Hugging Face", timeout=3)

        self.push_screen(HfUrlModal(), _on_loaded)

    def action_copy_command(self) -> None:
        if not self._current_cmd:
            return
        copied_native = _copy_to_system_clipboard(self._current_cmd)
        try:
            # Also emit OSC 52 for SSH / remote terminals
            self.copy_to_clipboard(self._current_cmd)
        except Exception:
            pass
        if copied_native:
            self.notify(f"Copied to clipboard: {self._current_cmd}", title="Copied", timeout=3)
        else:
            self.notify(self._current_cmd, title="Run Command", timeout=4)


def run_tui(gpu: GpuSpec | None = None, *, auto_detected: bool = False) -> None:
    """Launch the interactive btop-style vramfit TUI."""
    if gpu is None:
        detected = detect_local_gpu()
        if detected is not None:
            gpu = detected
            auto_detected = True
    app = VramfitTUI(initial_gpu=gpu, auto_detected=auto_detected)
    app.run()
