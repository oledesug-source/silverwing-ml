"""SW-R03 native foundation, evaluation, and serving abstractions."""

from .abstractions import NativeAdapter, ModelAdapter, TokenizerAdapter
from .benchmark import NativeBenchmarkRunner, Swr03BenchmarkRunner, score_native_response
from .registry import ModelRegistry
from .service import InferenceService, ServiceError
from .training import Swr03Dataset, Swr03TrainingConfig, load_records, train_swr03

__all__ = [
    "NativeAdapter",
    "ModelAdapter",
    "TokenizerAdapter",
    "NativeBenchmarkRunner",
    "Swr03BenchmarkRunner",
    "score_native_response",
    "ModelRegistry",
    "InferenceService",
    "ServiceError",
    "Swr03TrainingConfig",
    "Swr03Dataset",
    "load_records",
    "train_swr03",
]
