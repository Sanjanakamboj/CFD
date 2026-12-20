"""Network, seeding and device helpers."""
import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and MPS) generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str = "auto") -> torch.device:
    """'auto' -> Apple MPS if available, else CPU."""
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def limit_threads(n: int | None = None) -> None:
    """Cap CPU threads (the Mac is shared with OpenFOAM runs). Default from PINN_THREADS or 4."""
    n = n or int(os.environ.get("PINN_THREADS", "4"))
    torch.set_num_threads(n)


class MLP(torch.nn.Module):
    """Fully connected tanh network with inputs rescaled from [lb, ub] to [-1, 1].

    Xavier-normal weights and zero biases, as in Raissi, Perdikaris & Karniadakis (2019).
    """

    def __init__(self, d_in, d_out, width, depth, lb, ub):
        super().__init__()
        self.register_buffer("lb", torch.as_tensor(lb, dtype=torch.float32))
        self.register_buffer("ub", torch.as_tensor(ub, dtype=torch.float32))
        layers, d = [], d_in
        for _ in range(depth):
            layers.append(torch.nn.Linear(d, width))
            d = width
        self.hidden = torch.nn.ModuleList(layers)
        self.out = torch.nn.Linear(d, d_out)
        for lin in [*self.hidden, self.out]:
            torch.nn.init.xavier_normal_(lin.weight)
            torch.nn.init.zeros_(lin.bias)

    def forward(self, x):
        h = 2.0 * (x - self.lb) / (self.ub - self.lb) - 1.0
        for lin in self.hidden:
            h = torch.tanh(lin(h))
        return self.out(h)


def n_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
