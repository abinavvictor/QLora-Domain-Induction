"""Section VI: QLoRA Domain Induction configuration, trainer, and Algorithm 1 grid search."""

from src.training.config import (
    ATTN_ONLY_MODULES,
    ATTN_MLP_MODULES,
    TABLE_II_SEARCH_SPACE,
    QLoRAHyperparams,
    QLoRAQuantizationConfig,
    BaseModelPreset,
    BASE_MODEL_PRESETS,
    enumerate_hyperparameter_grid,
    estimate_trainable_param_fraction,
)
from src.training.qlora_trainer import train_qlora_adapter
from src.training.grid_search import run_algorithm_1_domain_induction

__all__ = [
    "ATTN_ONLY_MODULES",
    "ATTN_MLP_MODULES",
    "TABLE_II_SEARCH_SPACE",
    "QLoRAHyperparams",
    "QLoRAQuantizationConfig",
    "BaseModelPreset",
    "BASE_MODEL_PRESETS",
    "enumerate_hyperparameter_grid",
    "estimate_trainable_param_fraction",
    "train_qlora_adapter",
    "run_algorithm_1_domain_induction",
]
