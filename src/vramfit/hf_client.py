from __future__ import annotations

from dataclasses import asdict
import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from vramfit.models import ModelSpec

HF_CONFIG_URL = "https://huggingface.co/{model_id}/resolve/main/config.json"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "vramfit"
CUSTOM_MODELS_FILE = DEFAULT_CACHE_DIR / "custom_models.json"

_HF_URL_RE = re.compile(
    r"^https?://(?:www\.)?huggingface\.co/([^/\s]+/[^/\s]+)(?:/.*)?$",
    re.IGNORECASE,
)


def normalize_hf_model_id(raw: str) -> str:
    """Extract 'org/repo' from full Hugging Face URLs, or return the cleaned input."""
    cleaned = raw.strip().rstrip("/")
    match = _HF_URL_RE.match(cleaned)
    if match:
        return match.group(1)
    return cleaned

# Architectures that use standard 2-matrix MLP instead of 3-matrix gated MLP (SwiGLU/GeGLU).
NON_GATED_ARCHITECTURES = {
    "gpt2",
    "gpt_neo",
    "gpt_neox",
    "gptj",
    "opt",
    "bloom",
    "falcon",
}


class ModelConfigError(RuntimeError):
    """Raised when a model config cannot be fetched or parsed."""


def _cache_path(model_id: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    safe_name = model_id.strip().replace("/", "__").replace("\\", "__")
    return cache_dir / f"{safe_name}.json"


def fetch_hf_config(
    model_id: str,
    *,
    use_cache: bool = True,
    hf_token: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    timeout: float = 15.0,
) -> dict:
    """Load config.json from a local path, disk cache, or Hugging Face Hub."""
    local_path = Path(model_id)
    if local_path.is_dir():
        local_path = local_path / "config.json"
    if local_path.is_file():
        try:
            return json.loads(local_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelConfigError(f"Failed to read local config '{local_path}': {exc}") from exc

    model_id = normalize_hf_model_id(model_id)
    cached = _cache_path(model_id, cache_dir)
    if use_cache and cached.is_file():
        try:
            return json.loads(cached.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass  # Corrupted cache; fall through to re-fetch.

    url = HF_CONFIG_URL.format(model_id=model_id.strip())
    headers = {"User-Agent": "vramfit/0.1.0"}
    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = Request(url, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            raw_bytes = response.read()
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise ModelConfigError(
                f"Model '{model_id}' not found or access denied (HTTP {exc.code}). "
                "Check the repo name, or set the HF_TOKEN environment variable if it is gated/private."
            ) from exc
        if exc.code == 404:
            raise ModelConfigError(
                f"Model '{model_id}' not found on Hugging Face (HTTP 404)."
            ) from exc
        raise ModelConfigError(f"Hugging Face returned HTTP {exc.code} for '{model_id}'.") from exc
    except URLError as exc:
        raise ModelConfigError(
            f"Could not reach Hugging Face to fetch '{model_id}': {exc.reason}"
        ) from exc

    try:
        config = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelConfigError(f"Invalid JSON in config.json for '{model_id}': {exc}") from exc

    if use_cache:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(config, indent=2), encoding="utf-8")
        except OSError:
            pass  # Cache write failure should not break estimation.

    return config


def parse_hf_config(model_id: str, config: dict) -> ModelSpec:
    """Extract normalized ModelSpec from a Hugging Face config.json dictionary."""
    # Multimodal models (e.g. Gemma-3, Qwen2-VL, Llama-3.2-Vision) nest LLM params in text_config.
    if "text_config" in config and isinstance(config["text_config"], dict):
        cfg = config["text_config"]
    else:
        cfg = config

    model_type = str(cfg.get("model_type", config.get("model_type", "unknown"))).lower()
    architectures = config.get("architectures") or cfg.get("architectures") or []
    architecture = str(architectures[0]) if architectures else model_type

    hidden_size = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model")
    num_layers = cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers")
    num_attention_heads = (
        cfg.get("num_attention_heads") or cfg.get("n_head") or cfg.get("num_heads")
    )
    vocab_size = cfg.get("vocab_size")

    missing = [
        name
        for name, val in [
            ("hidden_size", hidden_size),
            ("num_hidden_layers", num_layers),
            ("num_attention_heads", num_attention_heads),
            ("vocab_size", vocab_size),
        ]
        if not val
    ]
    if missing:
        raise ModelConfigError(
            f"Config for '{model_id}' is missing required fields: {', '.join(missing)}"
        )

    num_kv_heads = int(cfg.get("num_key_value_heads") or num_attention_heads)
    head_dim = int(cfg.get("head_dim") or (int(hidden_size) // int(num_attention_heads)))

    # MoE support (Mixtral, Qwen-MoE, DeepSeek-MoE, etc.)
    num_experts = int(
        cfg.get("num_local_experts")
        or cfg.get("num_experts")
        or cfg.get("n_routed_experts")
        or 1
    )
    num_active_experts = int(
        cfg.get("num_experts_per_tok") or cfg.get("num_selected_experts") or 1
    )
    if num_experts == 1:
        num_active_experts = 1

    intermediate_size = (
        cfg.get("moe_intermediate_size")
        if num_experts > 1 and cfg.get("moe_intermediate_size")
        else cfg.get("intermediate_size") or cfg.get("n_inner") or (4 * int(hidden_size))
    )

    max_position_embeddings = int(
        cfg.get("max_position_embeddings")
        or cfg.get("n_positions")
        or cfg.get("seq_length")
        or 4096
    )

    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))
    is_gated_mlp = model_type not in NON_GATED_ARCHITECTURES

    # Detect pre-quantized Hugging Face checkpoints (AWQ, GPTQ, bitsandbytes, FP8)
    default_quant: str | None = None
    qcfg = config.get("quantization_config") or cfg.get("quantization_config")
    if isinstance(qcfg, dict):
        qmethod = str(qcfg.get("quant_method", "")).lower()
        bits = qcfg.get("bits")
        if qcfg.get("load_in_4bit") or bits == 4 or qmethod in ("awq", "gptq"):
            default_quant = "nf4" if qmethod == "bitsandbytes" else "int4"
        elif qcfg.get("load_in_8bit") or bits == 8:
            default_quant = "int8"
        elif "fp8" in qmethod or "fbgemm_fp8" in qmethod:
            default_quant = "fp8"

    return ModelSpec(
        model_id=normalize_hf_model_id(model_id),
        architecture=architecture,
        hidden_size=int(hidden_size),
        num_layers=int(num_layers),
        num_attention_heads=int(num_attention_heads),
        num_kv_heads=num_kv_heads,
        intermediate_size=int(intermediate_size),
        vocab_size=int(vocab_size),
        max_position_embeddings=max_position_embeddings,
        head_dim=head_dim,
        tie_word_embeddings=tie_word_embeddings,
        num_experts=num_experts,
        num_active_experts=num_active_experts,
        is_gated_mlp=is_gated_mlp,
        default_quant=default_quant,
    )


def load_model_spec(
    model_id_or_path: str,
    *,
    use_cache: bool = True,
    hf_token: str | None = None,
) -> ModelSpec:
    """Convenience helper: fetch config.json and parse it into a ModelSpec."""
    config = fetch_hf_config(model_id_or_path, use_cache=use_cache, hf_token=hf_token)
    return parse_hf_config(model_id_or_path, config)


def load_saved_custom_specs(path: Path = CUSTOM_MODELS_FILE) -> list[ModelSpec]:
    """Load user-added Hugging Face ModelSpecs saved between TUI sessions."""
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        specs: list[ModelSpec] = []
        for item in raw:
            if isinstance(item, dict) and "model_id" in item:
                specs.append(ModelSpec(**item))
        return specs
    except (OSError, json.JSONDecodeError, TypeError):
        return []


def save_custom_specs(specs: list[ModelSpec], path: Path = CUSTOM_MODELS_FILE) -> None:
    """Persist user-added Hugging Face ModelSpecs to ~/.cache/vramfit/custom_models.json."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(s) for s in specs]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass
