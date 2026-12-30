"""SW-R05 checkpoint qualification utilities.

The package keeps native and tool-assisted tracks separate and does not promote
any checkpoint.  It is intentionally independent of the SW-R04 release schema.
"""

from .benchmark import BenchmarkRunner, load_release, score_response
from .native import Swr05NativeAdapter

__all__ = ["BenchmarkRunner", "Swr05NativeAdapter", "load_release", "score_response"]
