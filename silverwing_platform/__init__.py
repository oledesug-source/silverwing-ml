"""SW-R02 executable capabilities and evidence utilities."""

from .math_engine import MathEngine, MathError, UnsupportedQuestion, answers_equivalent

__all__ = ["MathEngine", "MathError", "UnsupportedQuestion", "answers_equivalent"]
__version__ = "swr02-v1"
