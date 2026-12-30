"""Executable descriptive statistics and statistical tests."""

from __future__ import annotations

import numpy as np
import scipy
from scipy import stats


class StatisticsEngine:
    name = "statistics"
    version = f"numpy-{np.__version__};scipy-{scipy.__version__}"

    def execute(self, operation: str, **kwargs):
        if operation == "describe":
            values = np.asarray(kwargs["values"], dtype=float)
            if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
                raise ValueError("values must be a finite one-dimensional sample with at least two values")
            return {
                "count": int(values.size),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "variance_population": float(np.var(values, ddof=0)),
                "variance_sample": float(np.var(values, ddof=1)),
                "std_sample": float(np.std(values, ddof=1)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
        if operation == "correlation":
            left = np.asarray(kwargs["x"], dtype=float)
            right = np.asarray(kwargs["y"], dtype=float)
            if left.shape != right.shape or left.size < 2:
                raise ValueError("x and y must have equal shape and at least two values")
            result = stats.pearsonr(left, right)
            return {"pearson_r": float(result.statistic), "p_value": float(result.pvalue), "n": int(left.size)}
        if operation == "linear_regression":
            left = np.asarray(kwargs["x"], dtype=float)
            right = np.asarray(kwargs["y"], dtype=float)
            if left.shape != right.shape or left.size < 2:
                raise ValueError("x and y must have equal shape and at least two values")
            slope, intercept = np.polyfit(left, right, 1)
            predicted = slope * left + intercept
            residual = float(np.sum((right - predicted) ** 2))
            total = float(np.sum((right - np.mean(right)) ** 2))
            return {"slope": float(slope), "intercept": float(intercept), "r_squared": float(1 - residual / total) if total else 1.0}
        if operation == "ttest_ind":
            left = np.asarray(kwargs["x"], dtype=float)
            right = np.asarray(kwargs["y"], dtype=float)
            result = stats.ttest_ind(left, right, equal_var=False)
            return {"statistic": float(result.statistic), "p_value": float(result.pvalue), "df": float(result.df)}
        raise ValueError(f"unsupported statistics operation: {operation}")
