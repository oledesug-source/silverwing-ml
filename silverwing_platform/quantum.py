"""Quantum circuit execution on Qiskit's local statevector simulator.

This is simulator qualification only.  It does not claim access to a quantum
processing unit or a cloud quantum service.
"""

from __future__ import annotations

import qiskit
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def _complex(value):
    return [float(value.real), float(value.imag)]


class QuantumEngine:
    name = "quantum"
    version = qiskit.__version__
    execution_backend = "qiskit.statevector.Statevector"

    def execute(self, operation: str, **kwargs):
        if operation == "bell_state":
            circuit = QuantumCircuit(2)
            circuit.h(0)
            circuit.cx(0, 1)
            state = Statevector.from_instruction(circuit)
            probabilities = (state.probabilities()).tolist()
            return {
                "backend": self.execution_backend,
                "statevector": [_complex(value) for value in state.data],
                "probabilities": probabilities,
                "norm": float(sum(probabilities)),
                "expected_nonzero_indices": [0, 3],
            }
        if operation == "hadamard":
            circuit = QuantumCircuit(1)
            circuit.h(0)
            state = Statevector.from_instruction(circuit)
            probabilities = state.probabilities().tolist()
            return {"backend": self.execution_backend, "statevector": [_complex(v) for v in state.data], "probabilities": probabilities, "norm": float(sum(probabilities))}
        if operation == "pauli_x":
            circuit = QuantumCircuit(1)
            circuit.x(0)
            state = Statevector.from_instruction(circuit)
            return {"backend": self.execution_backend, "statevector": [_complex(v) for v in state.data], "probabilities": state.probabilities().tolist()}
        raise ValueError(f"unsupported quantum operation: {operation}")
