"""Real numerical scientific operations using NumPy and SciPy."""

from __future__ import annotations

import numpy as np
import scipy
from scipy import integrate

from .math_engine import parse_expression, x


class ScientificEngine:
    name = "scientific"
    version = f"numpy-{np.__version__};scipy-{scipy.__version__}"

    def execute(self, operation: str, **kwargs):
        if operation == "linear_solve":
            matrix = np.asarray(kwargs["matrix"], dtype=float)
            rhs = np.asarray(kwargs["rhs"], dtype=float)
            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or rhs.shape[0] != matrix.shape[0]:
                raise ValueError("matrix must be square and rhs must have a matching dimension")
            solution = np.linalg.solve(matrix, rhs)
            residual = matrix @ solution - rhs
            return {
                "solution": solution.tolist(),
                "residual_max_abs": float(np.max(np.abs(residual))),
                "matrix": matrix.tolist(),
            }
        if operation == "eigenvalues":
            matrix = np.asarray(kwargs["matrix"], dtype=float)
            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
                raise ValueError("matrix must be square")
            values = np.linalg.eigvals(matrix)
            return {"eigenvalues": [[float(v.real), float(v.imag)] for v in values]}
        if operation == "integrate":
            expression = parse_expression(kwargs["expression"])
            function = __import__("sympy").lambdify(x, expression, modules="numpy")
            lower, upper = float(kwargs["lower"]), float(kwargs["upper"])
            value, error = integrate.quad(function, lower, upper, epsabs=1e-10, epsrel=1e-10, limit=100)
            return {"value": float(value), "estimated_error": float(error), "lower": lower, "upper": upper, "expression": kwargs["expression"]}
        if operation == "matrix_multiply":
            left = np.asarray(kwargs["left"], dtype=float)
            right = np.asarray(kwargs["right"], dtype=float)
            result = left @ right
            return {"result": result.tolist(), "shape": list(result.shape)}
        raise ValueError(f"unsupported scientific operation: {operation}")
