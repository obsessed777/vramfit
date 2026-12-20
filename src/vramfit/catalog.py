from __future__ import annotations

import json
from pathlib import Path

from vramfit.models import CatalogModel, ModelSpec

# Curated open-weight LLM catalog with real architectural parameters for instant offline picks.
_CURATED_MODEL_CATALOG: tuple[CatalogModel, ...] = (
    # --- Qwen 3 family (2025) ---
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen3-1.7B",
            architecture="Qwen3ForCausalLM",
            hidden_size=2048,
            num_layers=28,
            num_attention_heads=16,
            num_kv_heads=8,
            intermediate_size=6144,
            vocab_size=151936,
            max_position_embeddings=40960,
            head_dim=128,
            tie_word_embeddings=True,
        ),
        family="qwen",
        display_name="Qwen 3 1.7B",
        quality_score=58.0,
        tasks=("general", "chat", "reasoning"),
        ollama_tag="qwen3:1.7b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen3-4B",
            architecture="Qwen3ForCausalLM",
            hidden_size=2560,
            num_layers=36,
            num_attention_heads=32,
            num_kv_heads=8,
            intermediate_size=9728,
            vocab_size=151936,
            max_position_embeddings=40960,
            head_dim=128,
            tie_word_embeddings=True,
        ),
        family="qwen",
        display_name="Qwen 3 4B",
        quality_score=72.0,
        tasks=("general", "chat", "reasoning"),
        ollama_tag="qwen3:4b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen3-8B",
            architecture="Qwen3ForCausalLM",
            hidden_size=4096,
            num_layers=36,
            num_attention_heads=32,
            num_kv_heads=8,
            intermediate_size=12288,
            vocab_size=151936,
            max_position_embeddings=40960,
            head_dim=128,
        ),
        family="qwen",
        display_name="Qwen 3 8B",
        quality_score=81.5,
        tasks=("general", "chat", "coding", "reasoning"),
        ollama_tag="qwen3:8b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen3-14B",
            architecture="Qwen3ForCausalLM",
            hidden_size=5120,
            num_layers=40,
            num_attention_heads=40,
            num_kv_heads=8,
            intermediate_size=17408,
            vocab_size=151936,
            max_position_embeddings=40960,
            head_dim=128,
        ),
        family="qwen",
        display_name="Qwen 3 14B",
        quality_score=89.0,
        tasks=("general", "chat", "coding", "reasoning"),
        ollama_tag="qwen3:14b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen3-30B-A3B",
            architecture="Qwen3MoeForCausalLM",
            hidden_size=2048,
            num_layers=48,
            num_attention_heads=32,
            num_kv_heads=4,
            intermediate_size=768,
            vocab_size=151936,
            max_position_embeddings=40960,
            head_dim=128,
            num_experts=128,
            num_active_experts=8,
        ),
        family="qwen",
        display_name="Qwen 3 30B-A3B (MoE)",
        quality_score=91.5,
        tasks=("general", "chat", "coding", "reasoning"),
        ollama_tag="qwen3:30b-a3b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen3-32B",
            architecture="Qwen3ForCausalLM",
            hidden_size=5120,
            num_layers=64,
            num_attention_heads=64,
            num_kv_heads=8,
            intermediate_size=25600,
            vocab_size=151936,
            max_position_embeddings=40960,
            head_dim=128,
        ),
        family="qwen",
        display_name="Qwen 3 32B",
        quality_score=94.5,
        tasks=("general", "chat", "coding", "reasoning"),
        ollama_tag="qwen3:32b",
    ),
    # --- Qwen 2.5 family ---
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen2.5-3B-Instruct",
            architecture="Qwen2ForCausalLM",
            hidden_size=2048,
            num_layers=36,
            num_attention_heads=16,
            num_kv_heads=2,
            intermediate_size=11008,
            vocab_size=151936,
            max_position_embeddings=32768,
            head_dim=128,
            tie_word_embeddings=True,
        ),
        family="qwen",
        display_name="Qwen 2.5 3B",
        quality_score=62.0,
        tasks=("general", "chat"),
        ollama_tag="qwen2.5:3b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            architecture="Qwen2ForCausalLM",
            hidden_size=3584,
            num_layers=28,
            num_attention_heads=28,
            num_kv_heads=4,
            intermediate_size=18944,
            vocab_size=152064,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="qwen",
        display_name="Qwen 2.5 7B",
        quality_score=74.0,
        tasks=("general", "chat", "coding"),
        ollama_tag="qwen2.5:7b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen2.5-Coder-7B-Instruct",
            architecture="Qwen2ForCausalLM",
            hidden_size=3584,
            num_layers=28,
            num_attention_heads=28,
            num_kv_heads=4,
            intermediate_size=18944,
            vocab_size=152064,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="qwen",
        display_name="Qwen 2.5 Coder 7B",
        quality_score=77.0,
        tasks=("coding",),
        ollama_tag="qwen2.5-coder:7b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen2.5-14B-Instruct",
            architecture="Qwen2ForCausalLM",
            hidden_size=5120,
            num_layers=48,
            num_attention_heads=40,
            num_kv_heads=8,
            intermediate_size=13824,
            vocab_size=152064,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="qwen",
        display_name="Qwen 2.5 14B",
        quality_score=84.0,
        tasks=("general", "chat", "coding"),
        ollama_tag="qwen2.5:14b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen2.5-Coder-14B-Instruct",
            architecture="Qwen2ForCausalLM",
            hidden_size=5120,
            num_layers=48,
            num_attention_heads=40,
            num_kv_heads=8,
            intermediate_size=13824,
            vocab_size=152064,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="qwen",
        display_name="Qwen 2.5 Coder 14B",
        quality_score=87.0,
        tasks=("coding",),
        ollama_tag="qwen2.5-coder:14b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen2.5-32B-Instruct",
            architecture="Qwen2ForCausalLM",
            hidden_size=5120,
            num_layers=64,
            num_attention_heads=40,
            num_kv_heads=8,
            intermediate_size=27648,
            vocab_size=152064,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="qwen",
        display_name="Qwen 2.5 32B",
        quality_score=91.0,
        tasks=("general", "chat", "coding"),
        ollama_tag="qwen2.5:32b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen2.5-Coder-32B-Instruct",
            architecture="Qwen2ForCausalLM",
            hidden_size=5120,
            num_layers=64,
            num_attention_heads=40,
            num_kv_heads=8,
            intermediate_size=27648,
            vocab_size=152064,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="qwen",
        display_name="Qwen 2.5 Coder 32B",
        quality_score=94.0,
        tasks=("coding",),
        ollama_tag="qwen2.5-coder:32b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="Qwen/Qwen2.5-72B-Instruct",
            architecture="Qwen2ForCausalLM",
            hidden_size=8192,
            num_layers=80,
            num_attention_heads=64,
            num_kv_heads=8,
            intermediate_size=29568,
            vocab_size=152064,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="qwen",
        display_name="Qwen 2.5 72B",
        quality_score=96.0,
        tasks=("general", "chat", "coding"),
        ollama_tag="qwen2.5:72b",
    ),
    # --- Llama 3 / 4 family ---
    CatalogModel(
        spec=ModelSpec(
            model_id="meta-llama/Llama-3.2-1B-Instruct",
            architecture="LlamaForCausalLM",
            hidden_size=2048,
            num_layers=16,
            num_attention_heads=32,
            num_kv_heads=8,
            intermediate_size=8192,
            vocab_size=128256,
            max_position_embeddings=131072,
            head_dim=64,
            tie_word_embeddings=True,
        ),
        family="llama",
        display_name="Llama 3.2 1B",
        quality_score=52.0,
        tasks=("general", "chat"),
        ollama_tag="llama3.2:1b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="meta-llama/Llama-3.2-3B-Instruct",
            architecture="LlamaForCausalLM",
            hidden_size=3072,
            num_layers=28,
            num_attention_heads=24,
            num_kv_heads=8,
            intermediate_size=8192,
            vocab_size=128256,
            max_position_embeddings=131072,
            head_dim=128,
            tie_word_embeddings=True,
        ),
        family="llama",
        display_name="Llama 3.2 3B",
        quality_score=61.0,
        tasks=("general", "chat"),
        ollama_tag="llama3.2:3b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="meta-llama/Llama-3.1-8B-Instruct",
            architecture="LlamaForCausalLM",
            hidden_size=4096,
            num_layers=32,
            num_attention_heads=32,
            num_kv_heads=8,
            intermediate_size=14336,
            vocab_size=128256,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="llama",
        display_name="Llama 3.1 8B",
        quality_score=73.0,
        tasks=("general", "chat"),
        ollama_tag="llama3.1:8b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="meta-llama/Llama-3.3-70B-Instruct",
            architecture="LlamaForCausalLM",
            hidden_size=8192,
            num_layers=80,
            num_attention_heads=64,
            num_kv_heads=8,
            intermediate_size=28672,
            vocab_size=128256,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="llama",
        display_name="Llama 3.3 70B",
        quality_score=95.0,
        tasks=("general", "chat", "coding"),
        ollama_tag="llama3.3:70b",
    ),
    # --- DeepSeek R1 Distill family ---
    CatalogModel(
        spec=ModelSpec(
            model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
            architecture="Qwen2ForCausalLM",
            hidden_size=3584,
            num_layers=28,
            num_attention_heads=28,
            num_kv_heads=4,
            intermediate_size=18944,
            vocab_size=152064,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="deepseek",
        display_name="DeepSeek R1 Distill 7B",
        quality_score=76.0,
        tasks=("reasoning", "coding"),
        ollama_tag="deepseek-r1:7b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            architecture="Qwen2ForCausalLM",
            hidden_size=5120,
            num_layers=48,
            num_attention_heads=40,
            num_kv_heads=8,
            intermediate_size=13824,
            vocab_size=152064,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="deepseek",
        display_name="DeepSeek R1 Distill 14B",
        quality_score=86.0,
        tasks=("reasoning", "coding"),
        ollama_tag="deepseek-r1:14b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
            architecture="Qwen2ForCausalLM",
            hidden_size=5120,
            num_layers=64,
            num_attention_heads=40,
            num_kv_heads=8,
            intermediate_size=27648,
            vocab_size=152064,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="deepseek",
        display_name="DeepSeek R1 Distill 32B",
        quality_score=93.0,
        tasks=("reasoning", "coding"),
        ollama_tag="deepseek-r1:32b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
            architecture="LlamaForCausalLM",
            hidden_size=8192,
            num_layers=80,
            num_attention_heads=64,
            num_kv_heads=8,
            intermediate_size=28672,
            vocab_size=128256,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="deepseek",
        display_name="DeepSeek R1 Distill 70B",
        quality_score=96.5,
        tasks=("reasoning", "coding"),
        ollama_tag="deepseek-r1:70b",
    ),
    # --- Gemma 3 family (2025) ---
    CatalogModel(
        spec=ModelSpec(
            model_id="google/gemma-3-4b-it",
            architecture="Gemma3ForConditionalGeneration",
            hidden_size=2560,
            num_layers=34,
            num_attention_heads=8,
            num_kv_heads=4,
            intermediate_size=10240,
            vocab_size=262208,
            max_position_embeddings=131072,
            head_dim=256,
            tie_word_embeddings=True,
        ),
        family="gemma",
        display_name="Gemma 3 4B",
        quality_score=71.0,
        tasks=("general", "chat"),
        ollama_tag="gemma3:4b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="google/gemma-3-12b-it",
            architecture="Gemma3ForConditionalGeneration",
            hidden_size=3840,
            num_layers=48,
            num_attention_heads=16,
            num_kv_heads=8,
            intermediate_size=15360,
            vocab_size=262208,
            max_position_embeddings=131072,
            head_dim=256,
            tie_word_embeddings=True,
        ),
        family="gemma",
        display_name="Gemma 3 12B",
        quality_score=85.5,
        tasks=("general", "chat"),
        ollama_tag="gemma3:12b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="google/gemma-3-27b-it",
            architecture="Gemma3ForConditionalGeneration",
            hidden_size=5376,
            num_layers=62,
            num_attention_heads=32,
            num_kv_heads=16,
            intermediate_size=21504,
            vocab_size=262208,
            max_position_embeddings=131072,
            head_dim=128,
            tie_word_embeddings=True,
        ),
        family="gemma",
        display_name="Gemma 3 27B",
        quality_score=92.0,
        tasks=("general", "chat"),
        ollama_tag="gemma3:27b",
    ),
    # --- Gemma 2 family ---
    CatalogModel(
        spec=ModelSpec(
            model_id="google/gemma-2-9b-it",
            architecture="Gemma2ForCausalLM",
            hidden_size=3584,
            num_layers=42,
            num_attention_heads=16,
            num_kv_heads=8,
            intermediate_size=14336,
            vocab_size=256000,
            max_position_embeddings=8192,
            head_dim=256,
            tie_word_embeddings=True,
        ),
        family="gemma",
        display_name="Gemma 2 9B",
        quality_score=78.0,
        tasks=("general", "chat"),
        ollama_tag="gemma2:9b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="google/gemma-2-27b-it",
            architecture="Gemma2ForCausalLM",
            hidden_size=4608,
            num_layers=46,
            num_attention_heads=32,
            num_kv_heads=16,
            intermediate_size=36864,
            vocab_size=256000,
            max_position_embeddings=8192,
            head_dim=128,
            tie_word_embeddings=True,
        ),
        family="gemma",
        display_name="Gemma 2 27B",
        quality_score=88.0,
        tasks=("general", "chat"),
        ollama_tag="gemma2:27b",
    ),
    # --- Mistral family ---
    CatalogModel(
        spec=ModelSpec(
            model_id="mistralai/Mistral-7B-Instruct-v0.3",
            architecture="MistralForCausalLM",
            hidden_size=4096,
            num_layers=32,
            num_attention_heads=32,
            num_kv_heads=8,
            intermediate_size=14336,
            vocab_size=32768,
            max_position_embeddings=32768,
            head_dim=128,
        ),
        family="mistral",
        display_name="Mistral 7B v0.3",
        quality_score=70.0,
        tasks=("general", "chat"),
        ollama_tag="mistral:7b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="mistralai/Mistral-Nemo-Instruct-2407",
            architecture="MistralForCausalLM",
            hidden_size=5120,
            num_layers=40,
            num_attention_heads=32,
            num_kv_heads=8,
            intermediate_size=14336,
            vocab_size=131072,
            max_position_embeddings=131072,
            head_dim=128,
        ),
        family="mistral",
        display_name="Mistral Nemo 12B",
        quality_score=80.0,
        tasks=("general", "chat"),
        ollama_tag="mistral-nemo:12b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="mistralai/Codestral-22B-v0.1",
            architecture="MistralForCausalLM",
            hidden_size=6144,
            num_layers=56,
            num_attention_heads=48,
            num_kv_heads=8,
            intermediate_size=16384,
            vocab_size=32768,
            max_position_embeddings=32768,
            head_dim=128,
        ),
        family="mistral",
        display_name="Codestral 22B",
        quality_score=88.5,
        tasks=("coding",),
        ollama_tag="codestral:22b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="mistralai/Mistral-Small-24B-Instruct-2501",
            architecture="MistralForCausalLM",
            hidden_size=5120,
            num_layers=40,
            num_attention_heads=32,
            num_kv_heads=8,
            intermediate_size=32768,
            vocab_size=131072,
            max_position_embeddings=32768,
            head_dim=128,
        ),
        family="mistral",
        display_name="Mistral Small 24B",
        quality_score=89.0,
        tasks=("general", "chat", "coding"),
        ollama_tag="mistral-small:24b",
    ),
    # --- Phi family ---
    CatalogModel(
        spec=ModelSpec(
            model_id="microsoft/Phi-4-mini-instruct",
            architecture="Phi3ForCausalLM",
            hidden_size=3072,
            num_layers=32,
            num_attention_heads=24,
            num_kv_heads=8,
            intermediate_size=8192,
            vocab_size=200064,
            max_position_embeddings=131072,
            head_dim=128,
            tie_word_embeddings=True,
        ),
        family="phi",
        display_name="Phi-4 Mini 3.8B",
        quality_score=71.5,
        tasks=("general", "chat", "reasoning"),
        ollama_tag="phi4-mini:3.8b",
    ),
    CatalogModel(
        spec=ModelSpec(
            model_id="microsoft/phi-4",
            architecture="Phi3ForCausalLM",
            hidden_size=5120,
            num_layers=40,
            num_attention_heads=40,
            num_kv_heads=10,
            intermediate_size=17920,
            vocab_size=100352,
            max_position_embeddings=16384,
            head_dim=128,
        ),
        family="phi",
        display_name="Phi-4 14B",
        quality_score=86.5,
        tasks=("general", "reasoning", "coding"),
        ollama_tag="phi4:14b",
    ),
)

def _load_trending_models() -> tuple[CatalogModel, ...]:
    """Load optional weekly-synced trending HF models bundled alongside catalog.py."""
    path = Path(__file__).with_name("trending_catalog.json")
    if not path.is_file():
        return ()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return ()
        extras: list[CatalogModel] = []
        existing = {m.spec.model_id.lower() for m in _CURATED_MODEL_CATALOG}
        for item in raw:
            spec_dict = item.get("spec")
            if not isinstance(spec_dict, dict):
                continue
            spec = ModelSpec(**spec_dict)
            if spec.model_id.lower() in existing:
                continue
            extras.append(
                CatalogModel(
                    spec=spec,
                    family=str(item.get("family", "community")),
                    display_name=str(item.get("display_name", spec.model_id.split("/")[-1])),
                    quality_score=float(item.get("quality_score", 70.0)),
                    tasks=tuple(item.get("tasks") or ("general", "chat")),
                    ollama_tag=str(item.get("ollama_tag", "")),
                )
            )
            existing.add(spec.model_id.lower())
        return tuple(extras)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return ()


OPEN_MODEL_CATALOG: tuple[CatalogModel, ...] = _CURATED_MODEL_CATALOG + _load_trending_models()

SUPPORTED_FAMILIES: tuple[str, ...] = tuple(sorted({m.family for m in OPEN_MODEL_CATALOG}))
SUPPORTED_TASKS: tuple[str, ...] = ("general", "chat", "coding", "reasoning")

TASK_ALIASES: dict[str, str] = {
    "code": "coding",
    "dev": "coding",
    "programming": "coding",
    "reason": "reasoning",
    "think": "reasoning",
    "math": "reasoning",
    "all": "general",
    "default": "general",
}


def _norm_key(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def normalize_task(task: str) -> str:
    t = task.strip().lower()
    t = TASK_ALIASES.get(t, t)
    if t not in SUPPORTED_TASKS:
        raise ValueError(f"Unknown task '{task}'. Available: {', '.join(SUPPORTED_TASKS)}")
    return t


def filter_catalog(
    family: str | None = None,
    task: str | None = None,
) -> list[CatalogModel]:
    """Filter built-in catalog by family (supports 'qwen3', 'llama3', etc.) and task."""
    models = list(OPEN_MODEL_CATALOG)
    if family:
        fam_norm = _norm_key(family)
        models = [
            m
            for m in models
            if m.family == fam_norm
            or fam_norm in _norm_key(m.display_name)
            or fam_norm in _norm_key(m.spec.model_id)
        ]
        if not models:
            raise ValueError(
                f"Unknown model family '{family}'. Available: {', '.join(SUPPORTED_FAMILIES)}"
            )
    if task:
        t = normalize_task(task)
        models = [m for m in models if t in m.tasks]
    return models


def find_catalog_model(query: str) -> CatalogModel | None:
    """Resolve short names like 'qwen3:8b', 'qwen3-8b', or 'llama-3.1-8b' from built-in catalog."""
    q_raw = query.strip().lower()
    q_norm = _norm_key(query)
    for m in OPEN_MODEL_CATALOG:
        repo_short = m.spec.model_id.split("/")[-1].lower()
        if (
            q_raw == m.spec.model_id.lower()
            or q_raw == m.ollama_tag.lower()
            or q_raw == repo_short
            or q_norm == _norm_key(m.display_name)
            or q_norm == _norm_key(m.ollama_tag)
            or q_norm == _norm_key(repo_short)
        ):
            return m
    return None
