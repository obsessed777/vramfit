from __future__ import annotations

from dataclasses import asdict, dataclass, field

# Average bytes per weight parameter (including quantization block metadata where applicable).
QUANT_BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "q8_0": 1.0625,
    "q6_k": 0.82,
    "q4_k_m": 0.60,
    "nf4": 0.55,
    "int4": 0.50,
}

# Bytes per element for KV-cache tensors.
KV_QUANT_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}

# Bytes per trainable parameter for optimizer states (including fp32 master weights where needed).
OPTIMIZER_BYTES_PER_PARAM: dict[str, float] = {
    "adamw": 12.0,       # fp32 master copy (4) + momentum (4) + variance (4)
    "adamw_8bit": 6.0,   # fp32 master copy (4) + 8-bit m/v (2)
    "paged_adamw_8bit": 2.5,  # paged/quantized states in QLoRA
    "sgd": 4.0,          # momentum only
}

VALID_MODES = ("inference", "full", "lora", "qlora")


@dataclass(frozen=True)
class ModelSpec:
    """Architectural parameters extracted from a Hugging Face config.json."""

    model_id: str
    architecture: str
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    head_dim: int
    tie_word_embeddings: bool = False
    num_experts: int = 1
    num_active_experts: int = 1
    is_gated_mlp: bool = True
    default_quant: str | None = None

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1

    @property
    def total_params(self) -> int:
        """Analytical parameter count for a transformer decoder."""
        embeddings = self.vocab_size * self.hidden_size
        lm_head = 0 if self.tie_word_embeddings else self.vocab_size * self.hidden_size

        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        attn_per_layer = (
            self.hidden_size * q_dim  # Q projection
            + self.hidden_size * kv_dim  # K projection
            + self.hidden_size * kv_dim  # V projection
            + q_dim * self.hidden_size  # O projection
        )

        mlp_matrices = 3 if self.is_gated_mlp else 2
        single_mlp = mlp_matrices * self.hidden_size * self.intermediate_size
        if self.is_moe:
            router = self.hidden_size * self.num_experts
            mlp_per_layer = single_mlp * self.num_experts + router
        else:
            mlp_per_layer = single_mlp

        norms_per_layer = 2 * self.hidden_size
        all_layers = self.num_layers * (attn_per_layer + mlp_per_layer + norms_per_layer)
        final_norm = self.hidden_size

        return embeddings + lm_head + all_layers + final_norm

    @property
    def active_params(self) -> int:
        """Parameters active per forward pass (equals total_params for dense models)."""
        if not self.is_moe:
            return self.total_params

        mlp_matrices = 3 if self.is_gated_mlp else 2
        single_mlp = mlp_matrices * self.hidden_size * self.intermediate_size
        inactive_experts = max(0, self.num_experts - self.num_active_experts)
        inactive_mlp_params = self.num_layers * single_mlp * inactive_experts
        return self.total_params - inactive_mlp_params

    @property
    def total_params_b(self) -> float:
        return self.total_params / 1e9

    @property
    def active_params_b(self) -> float:
        return self.active_params / 1e9

    @property
    def attention_type(self) -> str:
        if self.num_kv_heads == 1:
            return "MQA"
        if self.num_kv_heads < self.num_attention_heads:
            return f"GQA {self.num_kv_heads}/{self.num_attention_heads}"
        return "MHA"


@dataclass(frozen=True)
class GpuSpec:
    """Hardware profile for a single GPU or Apple Silicon unified-memory machine."""

    key: str
    name: str
    vram_gb: float
    usable_vram_gb: float
    bandwidth_gb_s: float
    fp16_tflops: float
    category: str = "consumer"  # consumer | apple | datacenter
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryBreakdown:
    """VRAM usage breakdown in gigabytes (GiB, 1024^3 bytes)."""

    weights_gb: float
    kv_cache_gb: float
    activations_gb: float
    overhead_gb: float
    gradients_gb: float = 0.0
    optimizer_gb: float = 0.0
    lora_adapters_gb: float = 0.0

    @property
    def total_gb(self) -> float:
        return (
            self.weights_gb
            + self.lora_adapters_gb
            + self.kv_cache_gb
            + self.gradients_gb
            + self.optimizer_gb
            + self.activations_gb
            + self.overhead_gb
        )

    def to_dict(self) -> dict[str, float]:
        data = asdict(self)
        data["total_gb"] = round(self.total_gb, 3)
        return {k: round(v, 3) for k, v in data.items()}


@dataclass(frozen=True)
class GpuFitResult:
    """Compatibility and speed estimate for a specific GPU."""

    gpu: GpuSpec
    utilization: float  # required_vram / usable_vram (e.g. 0.45 = 45%)
    status: str         # "fits" | "tight" | "oom"
    est_tok_s: float
    train_hours: float | None = None

    def to_dict(self) -> dict:
        return {
            "gpu": self.gpu.name,
            "gpu_key": self.gpu.key,
            "vram_gb": self.gpu.vram_gb,
            "usable_vram_gb": self.gpu.usable_vram_gb,
            "utilization_pct": round(self.utilization * 100, 1),
            "status": self.status,
            "est_tok_s": round(self.est_tok_s, 1),
            "train_hours": round(self.train_hours, 2) if self.train_hours is not None else None,
        }


@dataclass(frozen=True)
class FitLimits:
    """Maximum feasible batch_size and context length on a target GPU."""

    gpu: GpuSpec
    max_batch_size: int
    max_ctx: int

    def to_dict(self) -> dict:
        return {
            "gpu": self.gpu.name,
            "max_batch_size": self.max_batch_size,
            "max_ctx": self.max_ctx,
        }


@dataclass(frozen=True)
class EstimateReport:
    """Complete VRAM, GPU compatibility, and throughput report."""

    spec: ModelSpec
    mode: str
    quant: str
    kv_quant: str
    ctx: int
    batch_size: int
    memory: MemoryBreakdown
    optimizer: str | None = None
    lora_rank: int | None = None
    grad_checkpointing: bool = False
    trainable_params: int = 0
    tokens: int | None = None
    target_gpu: GpuSpec | None = None
    gpu_fits: tuple[GpuFitResult, ...] = field(default_factory=tuple)
    fit_limits: FitLimits | None = None

    @property
    def total_gb(self) -> float:
        return self.memory.total_gb

    @property
    def fits_gpu(self) -> bool | None:
        if self.target_gpu is None:
            return None
        return self.total_gb <= self.target_gpu.usable_vram_gb

    def to_dict(self) -> dict:
        return {
            "model_id": self.spec.model_id,
            "architecture": self.spec.architecture,
            "total_params_b": round(self.spec.total_params_b, 2),
            "active_params_b": round(self.spec.active_params_b, 2),
            "trainable_params_m": round(self.trainable_params / 1e6, 2),
            "attention": self.spec.attention_type,
            "num_layers": self.spec.num_layers,
            "mode": self.mode,
            "quant": self.quant,
            "kv_quant": self.kv_quant,
            "ctx": self.ctx,
            "batch_size": self.batch_size,
            "optimizer": self.optimizer,
            "lora_rank": self.lora_rank,
            "grad_checkpointing": self.grad_checkpointing,
            "memory_gb": self.memory.to_dict(),
            "gpu_compatibility": [g.to_dict() for g in self.gpu_fits],
            "fit_limits": self.fit_limits.to_dict() if self.fit_limits else None,
        }


@dataclass(frozen=True)
class CatalogModel:
    """Curated open-weight LLM entry for instant offline recommendations."""

    spec: ModelSpec
    family: str           # qwen, llama, deepseek, gemma, mistral, phi
    display_name: str
    quality_score: float  # 0..100 normalized capability tier
    tasks: tuple[str, ...]  # general, coding, reasoning
    ollama_tag: str = ""


@dataclass(frozen=True)
class ModelRecommendation:
    """Single recommended model configuration for a target GPU."""

    tier: str             # "Balanced (Sweet Spot)" | "Max Quality" | "Fastest"
    model: CatalogModel
    quant: str
    recommended_ctx: int
    vram_gb: float
    utilization: float
    est_tok_s: float
    score: float

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "model_id": self.model.spec.model_id,
            "display_name": self.model.display_name,
            "family": self.model.family,
            "params_b": round(self.model.spec.total_params_b, 2),
            "quant": self.quant,
            "recommended_ctx": self.recommended_ctx,
            "vram_gb": round(self.vram_gb, 2),
            "utilization_pct": round(self.utilization * 100, 1),
            "est_tok_s": round(self.est_tok_s, 1),
            "ollama_tag": self.model.ollama_tag,
        }
