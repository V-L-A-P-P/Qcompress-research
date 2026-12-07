from __future__ import annotations

import pennylane as qml
import torch


def make_circuit(n: int = 8, entangle: bool = True, device_name: str = "default.qubit", diff_method: str = "best"):
    if n < 2:
        raise ValueError("at least two qubits required")
    dev = qml.device(device_name, wires=n, shots=None)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(alpha: torch.Tensor, theta: torch.Tensor):
        if alpha.shape != (n,) or theta.shape != (n, 5):
            raise ValueError(f"expected alpha ({n},) and theta ({n}, 5)")
        for j in range(n):
            qml.RY(alpha[j], wires=j)
        for j in range(n):
            qml.RX(theta[j, 0], wires=j)
            qml.RY(theta[j, 1], wires=j)
            qml.RZ(theta[j, 2], wires=j)
        if entangle:
            for j in range(n):
                qml.CNOT(wires=[j, (j + 1) % n])
        for j in range(n):
            qml.RX(theta[j, 3], wires=j)
            qml.RY(theta[j, 4], wires=j)
        return tuple(qml.expval(qml.PauliZ(j)) for j in range(n))

    return circuit


def output(circuit, alpha: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    return torch.stack(circuit(alpha, theta))


def make_batched_circuit(n: int = 8, entangle: bool = True, device_name: str = "default.qubit", diff_method: str = "best"):
    if n < 2:
        raise ValueError("at least two qubits required")
    dev = qml.device(device_name, wires=n, shots=None)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(alpha: torch.Tensor, theta: torch.Tensor):
        if alpha.ndim != 2 or alpha.shape[1] != n or theta.shape != (n, 5):
            raise ValueError(f"expected alpha (B, {n}) and theta ({n}, 5)")
        for j in range(n):
            qml.RY(alpha[:, j], wires=j)
        for j in range(n):
            qml.RX(theta[j, 0], wires=j)
            qml.RY(theta[j, 1], wires=j)
            qml.RZ(theta[j, 2], wires=j)
        if entangle:
            for j in range(n):
                qml.CNOT(wires=[j, (j + 1) % n])
        for j in range(n):
            qml.RX(theta[j, 3], wires=j)
            qml.RY(theta[j, 4], wires=j)
        return tuple(qml.expval(qml.PauliZ(j)) for j in range(n))

    return circuit


def batched_output(circuit, alpha: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    z = torch.stack(circuit(alpha, theta), dim=1)
    return z if alpha.shape[0] > 1 else z.reshape(1, -1)
