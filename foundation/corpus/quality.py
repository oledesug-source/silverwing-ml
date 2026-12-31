"""SW-R10C: data-quality primitives (no eval; deterministic; stdlib + numpy).

- normalise_text / exact_key: normalised exact-duplicate key.
- minhash_signatures / lsh_candidate_pairs: near-duplicate detection (Jaccard on word 3-grams).
- ngram_set / contamination_fraction: benchmark n-gram overlap (default 8-gram, configs/corpus.yaml).
- verify_arithmetic_claims: finds "<integer arithmetic> = <number>" claims and checks them with an
  AST allowlist evaluator (Fraction arithmetic only; no eval/exec).
"""

from __future__ import annotations

import ast
import hashlib
import re
from fractions import Fraction
from typing import Iterable

import numpy as np

_WS = re.compile(r"\s+")
_NONWORD = re.compile(r"[^0-9a-z]+")
_WORD = re.compile(r"[0-9a-z]+")


def normalise_text(text: str) -> str:
    return _WS.sub(" ", _NONWORD.sub(" ", text.lower())).strip()


def exact_key(text: str) -> str:
    return hashlib.sha256(normalise_text(text).encode("utf-8")).hexdigest()


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def shingles(text: str, k: int = 3) -> set[str]:
    w = words(text)
    if len(w) < k:
        return {" ".join(w)} if w else set()
    return {" ".join(w[i : i + k]) for i in range(len(w) - k + 1)}


_P = (1 << 61) - 1
_NUM_PERM = 64
_rng = np.random.default_rng(20260101)
_A = _rng.integers(1, _P, size=_NUM_PERM, dtype=np.uint64)
_B = _rng.integers(0, _P, size=_NUM_PERM, dtype=np.uint64)


def _hash64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") % _P


def minhash_signature(sh: set[str]) -> np.ndarray:
    if not sh:
        return np.full(_NUM_PERM, _P, dtype=np.uint64)
    h = np.array([_hash64(s) for s in sh], dtype=np.uint64)
    # (a*h + b) mod p, computed in Python ints per permutation to avoid uint64 overflow
    out = np.empty(_NUM_PERM, dtype=np.uint64)
    for i in range(_NUM_PERM):
        a, b = int(_A[i]), int(_B[i])
        out[i] = min((a * int(x) + b) % _P for x in h)
    return out


def lsh_candidate_pairs(sigs: list[np.ndarray], bands: int = 16) -> set[tuple[int, int]]:
    rows = _NUM_PERM // bands
    pairs: set[tuple[int, int]] = set()
    for band in range(bands):
        buckets: dict[bytes, list[int]] = {}
        for idx, sig in enumerate(sigs):
            key = sig[band * rows : (band + 1) * rows].tobytes()
            buckets.setdefault(key, []).append(idx)
        for members in buckets.values():
            if 1 < len(members) <= 200:
                for i in range(len(members)):
                    for j in range(i + 1, len(members)):
                        pairs.add((members[i], members[j]))
    return pairs


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def ngram_set(text: str, n: int = 8) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def contamination_fraction(text: str, bench_ngrams: set[tuple[str, ...]], n: int = 8) -> float:
    grams = ngram_set(text, n)
    if not grams:
        return 0.0
    return len(grams & bench_ngrams) / len(grams)


# ---------------------------------------------------------------- arithmetic verification

_ARITH_CHARS = set("0123456789.+-*/×÷() x")
_SPACED_TIMES = re.compile(r"(?<=\d) x (?=\d)")
_LEAD_NUM = re.compile(r"\s*(-?\d+(?:\.\d+)?(?:/\d+)?)")
_OPS = set("+-*/×÷x")
_ALLOWED_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}


class UnsafeExpression(ValueError):
    pass


def safe_eval_fraction(expr: str) -> Fraction:
    """Evaluate integer/decimal arithmetic using an AST allowlist. Never uses eval()."""
    tree = ast.parse(expr.replace("×", "*").replace("÷", "/").replace("x", "*"), mode="eval")

    def walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = walk(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise UnsafeExpression("division by zero")
            return _ALLOWED_BIN[type(node.op)](left, right)
        raise UnsafeExpression(f"disallowed node {type(node).__name__}")

    return walk(tree)


def _arithmetic_suffix(segment: str) -> str:
    """Longest arithmetic-only suffix of ``segment`` that is a self-contained expression.

    Rejected (returns ""): a suffix that starts right after a letter, ``^`` or ``_``
    (algebra such as ``x^2``, ``3x``, ``(…)x``), or that contains a letter other than a
    spaced ``x`` used as multiplication between digits (``114 x 702``).
    """
    i = len(segment)
    while i > 0 and segment[i - 1] in _ARITH_CHARS:
        i -= 1
    k = i
    while k < len(segment) and segment[k] == " ":
        k += 1
    if k < len(segment) and k > 0 and (segment[k - 1].isalpha() or segment[k - 1] in "^_"):
        return ""
    expr = segment[i:].strip()
    expr = _SPACED_TIMES.sub("*", expr)
    if "x" in expr or not expr:
        return ""
    return expr


def _matches(value: Fraction, claimed_text: str, target: Fraction) -> bool:
    """Exact match, or rounding to the precision the claim states.

    Integers and fractions must match exactly. A decimal claim with d places is accepted when
    |value - claim| is strictly less than half a unit in its last place (5 x 10^-(d+1)).
    So 84/512 = 0.1641 is accepted (0.0000375 < 0.00005), while 19% of 50 = 10 is rejected
    (9.5 is not strictly within 0.5 of 10).
    """
    if value == target:
        return True
    if "." not in claimed_text or "/" in claimed_text:
        return False
    decimals = len(claimed_text.strip().split(".")[1])
    return abs(value - target) < Fraction(5, 10 ** (decimals + 1))


def verify_arithmetic_claims(text: str) -> dict[str, int]:
    """Check every ``<arithmetic> = <number>`` link, including chains ``a = b = c``."""
    checked = correct = wrong = 0
    segments = text.split("=")
    for i in range(len(segments) - 1):
        expr = _arithmetic_suffix(segments[i])
        if not expr or not any(op in expr for op in _OPS) or not any(ch.isdigit() for ch in expr):
            continue
        m = _LEAD_NUM.match(segments[i + 1])
        if not m:
            continue
        try:
            value = safe_eval_fraction(expr)
        except (UnsafeExpression, SyntaxError, ZeroDivisionError, ValueError):
            continue
        try:
            target = safe_eval_fraction(m.group(1))
        except (UnsafeExpression, SyntaxError, ZeroDivisionError, ValueError):
            continue
        checked += 1
        if _matches(value, m.group(1), target):
            correct += 1
        else:
            wrong += 1
    return {"claims_checked": checked, "claims_correct": correct, "claims_wrong": wrong}
