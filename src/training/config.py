"""Section VI & Table II QLoRA Quantization & Hyperparameter Search Space."""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal


ATTN_ONLY_MODULES: List[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]
ATTN_MLP_MODULES: List[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# Exact Table II Hyperparameter Search Space from the paper
TABLE_II_SEARCH_SPACE: Dict[str, List[Any]] = {
    "lora_r": [8, 16, 32],
    "lora_alpha": [16, 32, 64],
    "lora_dropout": [0.0, 0.05, 0.1],
    "target_modules_preset": ["attn_only", "attn_mlp"],
    "learning_rate": [1e-4, 2e-4, 5e-4],
    "effective_batch_size": [16, 32],
    "num_train_epochs": [2, 3, 4],
}


@dataclass(frozen=True)
class BaseModelPreset:
    """Open-weight instruction-tuned base model configuration (Section VI-A)."""

    name: str
    hf_model_id: str
    params_billions: float
    hidden_size: int
    num_layers: int
    min_vram_gb_nf4: int
    role: Literal["treatment_8b", "ablation_b_70b", "local_cpu_lora"]


BASE_MODEL_PRESETS: Dict[str, BaseModelPreset] = {
    "llama31_8b": BaseModelPreset(
        name="llama31_8b",
        hf_model_id="meta-llama/Llama-3.1-8B-Instruct",
        params_billions=8.03,
        hidden_size=4096,
        num_layers=32,
        min_vram_gb_nf4=16,
        role="treatment_8b",
    ),
    "qwen25_7b": BaseModelPreset(
        name="qwen25_7b",
        hf_model_id="Qwen/Qwen2.5-7B-Instruct",
        params_billions=7.62,
        hidden_size=3584,
        num_layers=28,
        min_vram_gb_nf4=16,
        role="treatment_8b",
    ),
    "mistral_7b": BaseModelPreset(
        name="mistral_7b",
        hf_model_id="mistralai/Mistral-7B-Instruct-v0.3",
        params_billions=7.25,
        hidden_size=4096,
        num_layers=32,
        min_vram_gb_nf4=16,
        role="treatment_8b",
    ),
    "llama33_70b_ablation_b": BaseModelPreset(
        name="llama33_70b_ablation_b",
        hf_model_id="meta-llama/Llama-3.3-70B-Instruct",
        params_billions=70.6,
        hidden_size=8192,
        num_layers=80,
        min_vram_gb_nf4=48,
        role="ablation_b_70b",
    ),
    "qwen25_05b": BaseModelPreset(
        name="qwen25_05b",
        hf_model_id="Qwen/Qwen2.5-0.5B-Instruct",
        params_billions=0.494,
        hidden_size=896,
        num_layers=24,
        min_vram_gb_nf4=0,
        role="local_cpu_lora",
    ),
}


@dataclass
class QLoRAQuantizationConfig:
    """Section VI-B: 4-bit NF4 quantization with double quantization & bfloat16 compute."""

    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QLoRAHyperparams:
    """Single point h in Table II hyperparameter grid H."""

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules_preset: Literal["attn_only", "attn_mlp"] = "attn_mlp"
    learning_rate: float = 2e-4
    effective_batch_size: int = 16
    per_device_train_batch_size: int = 2
    num_train_epochs: int = 3
    max_seq_length: int = 1024
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    early_stopping_patience: int = 2
    seed: int = 42
    quantization: QLoRAQuantizationConfig = field(default_factory=QLoRAQuantizationConfig)

    @property
    def target_modules(self) -> List[str]:
        return (
            list(ATTN_ONLY_MODULES)
            if self.target_modules_preset == "attn_only"
            else list(ATTN_MLP_MODULES)
        )

    @property
    def gradient_accumulation_steps(self) -> int:
        return max(1, self.effective_batch_size // max(1, self.per_device_train_batch_size))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["target_modules"] = self.target_modules
        d["gradient_accumulation_steps"] = self.gradient_accumulation_steps
        return d


def enumerate_hyperparameter_grid(
    search_space: Dict[str, List[Any]] | None = None,
    *,
    per_device_batch_size: int = 2,
    max_configs: int | None = None,
    enforce_alpha_ge_r: bool = True,
) -> List[QLoRAHyperparams]:
    """Enumerate points h in H from Table II.

    Setting `enforce_alpha_ge_r=True` keeps standard LoRA scaling (alpha >= r)
    while remaining a strict subset of Table II.
    """
    space = search_space or TABLE_II_SEARCH_SPACE
    keys = [
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "target_modules_preset",
        "learning_rate",
        "effective_batch_size",
        "num_train_epochs",
    ]
    combos = itertools.product(*(space[k] for k in keys))
    grid: List[QLoRAHyperparams] = []

    for r, alpha, dropout, preset, lr, eff_bs, epochs in combos:
        if enforce_alpha_ge_r and alpha < r:
            continue
        grid.append(
            QLoRAHyperparams(
                lora_r=int(r),
                lora_alpha=int(alpha),
                lora_dropout=float(dropout),
                target_modules_preset=preset,
                learning_rate=float(lr),
                effective_batch_size=int(eff_bs),
                per_device_train_batch_size=per_device_batch_size,
                num_train_epochs=int(epochs),
            )
        )
        if max_configs is not None and len(grid) >= max_configs:
            break

    return grid


def estimate_trainable_param_fraction(
    base_preset: BaseModelPreset,
    hp: QLoRAHyperparams,
) -> Dict[str, Any]:
    """Analytical LoRA parameter budget verifying Section VI-C (~<1% trainable params).

    Accounts for Grouped Query Attention (GQA: k_proj/v_proj = d/4) in modern
    8B/70B instruction models (Llama-3.1, Qwen2.5, Mistral).
    """
    d = base_preset.hidden_size
    d_kv = d // 4
    layers = base_preset.num_layers
    r = hp.lora_r
    # Attention projections: q_proj & o_proj (d x d), k_proj & v_proj (d_kv x d)
    attn_params = layers * (2 * r * (d + d) + 2 * r * (d + d_kv))
    # MLP projections (SwiGLU: gate, up, down with intermediate ~3.5*d)
    mlp_params = 0
    if hp.target_modules_preset == "attn_mlp":
        d_ff = int(d * 3.5)
        mlp_params = layers * 3 * (r * (d + d_ff))
    trainable = attn_params + mlp_params
    total = int(base_preset.params_billions * 1e9)
    fraction = trainable / total
    return {
        "base_model": base_preset.hf_model_id,
        "total_params": total,
        "trainable_lora_params": trainable,
        "trainable_percent": round(fraction * 100.0, 4),
        "under_one_percent": fraction < 0.01,
        "estimated_vram_gb_nf4": base_preset.min_vram_gb_nf4,
    }
