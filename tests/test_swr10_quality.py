"""SW-R10C: quality primitives: normalisation, dedup, contamination, arithmetic verifier (no eval)."""

from __future__ import annotations

from fractions import Fraction

import pytest

from foundation.corpus.quality import (
    UnsafeExpression,
    contamination_fraction,
    exact_key,
    jaccard,
    lsh_candidate_pairs,
    minhash_signature,
    ngram_set,
    safe_eval_fraction,
    shingles,
    verify_arithmetic_claims,
)


def test_exact_key_ignores_case_punctuation_whitespace():
    assert exact_key("Hello,  World!") == exact_key("hello world")
    assert exact_key("hello world") != exact_key("hello there")


def test_near_duplicates_found_and_distinct_docs_not():
    base = "the distributive law expands a product into a sum of terms and each term is multiplied out " * 3
    near = base + "extra"
    other = "photosynthesis converts light energy into chemical energy stored in glucose molecules " * 3
    sigs = [minhash_signature(shingles(t)) for t in (base, near, other)]
    pairs = lsh_candidate_pairs(sigs)
    assert (0, 1) in pairs
    assert (0, 2) not in pairs and (1, 2) not in pairs
    assert jaccard(shingles(base), shingles(near)) > 0.85


def test_contamination_fraction_detects_benchmark_overlap():
    bench = ngram_set("Evaluate (53 + 71) times 8 minus 15. Give only the final integer please now")
    assert contamination_fraction("Evaluate (53 + 71) times 8 minus 15. Give only the final integer please now", bench) == 1.0
    assert contamination_fraction("completely unrelated sentence about rivers and mountains here", bench) == 0.0


@pytest.mark.parametrize("expr,value", [("(74/100) * 50", Fraction(37)), ("114 * 702", Fraction(80028)),
                                        ("-3 + 4 * 2", Fraction(5)), ("1/3", Fraction(1, 3))])
def test_safe_evaluator_correct(expr, value):
    assert safe_eval_fraction(expr) == value


@pytest.mark.parametrize("expr", ["__import__('os')", "open('x')", "2 ** 3", "(1).__class__", "1 if 1 else 2", "10/0"])
def test_safe_evaluator_rejects_non_arithmetic(expr):
    with pytest.raises((UnsafeExpression, SyntaxError, ValueError)):
        safe_eval_fraction(expr)


def test_arithmetic_verifier_counts_correct_and_wrong():
    text = "74% of 50 = (74/100) * 50 = 37. Then 114 * 702 = 80029 is wrong and 8 + 1 = 9 is right."
    res = verify_arithmetic_claims(text)
    assert res["claims_correct"] >= 2
    assert res["claims_wrong"] >= 1


def test_arithmetic_verifier_no_claims_yields_zero():
    assert verify_arithmetic_claims("No arithmetic here.") == {"claims_checked": 0, "claims_correct": 0, "claims_wrong": 0}


@pytest.mark.parametrize("text", [
    "Solve x^2 - 3x - 40 = 0.",                       # exponent and variable
    "Apply FOIL: 5*4x^2 + (5*0 + -8*4)x + -8*0 = 20x^2 - 32x.",  # algebra with x terms
    "2x + 4 = 10",                                    # variable coefficient
    "a(b + c) = ab + ac",                             # symbolic identity
])
def test_algebra_is_not_misread_as_arithmetic(text):
    res = verify_arithmetic_claims(text)
    assert res["claims_wrong"] == 0, res


def test_spaced_times_sign_is_arithmetic():
    assert verify_arithmetic_claims("114 x 702 = 80028")["claims_correct"] == 1
    assert verify_arithmetic_claims("114 x 702 = 80029")["claims_wrong"] == 1


def test_unreduced_fraction_claims_are_correct():
    res = verify_arithmetic_claims("Simplify: (5*7 + 3*1)/7 = 38/7 and 66/24 = 11/4.")
    assert res["claims_wrong"] == 0 and res["claims_correct"] == 2, res


def test_decimal_rounding_to_stated_precision_is_correct():
    assert verify_arithmetic_claims("The probability is 84/512 = 0.1641.")["claims_correct"] == 1


def test_integer_rounding_of_a_non_integer_is_wrong():
    res = verify_arithmetic_claims("What is 19% of 50? (19/100) * 50 = 10")
    assert res["claims_wrong"] == 1 and res["claims_correct"] == 0
