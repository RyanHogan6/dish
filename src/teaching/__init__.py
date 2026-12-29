"""Teaching loops for milestone 3."""

from src.teaching.train import (
    fit_spike_normalizer,
    normalize_spike_counts,
    spike_counts,
    teach_dish,
)
from src.teaching.torch_dish import TeachableDish, build_teachable_dish

__all__ = [
    "TeachableDish",
    "build_teachable_dish",
    "fit_spike_normalizer",
    "normalize_spike_counts",
    "spike_counts",
    "teach_dish",
]
