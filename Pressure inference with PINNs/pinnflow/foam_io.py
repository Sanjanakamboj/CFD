"""Minimal readers for ASCII OpenFOAM fields (internalField only, no external dependency)."""
import re
from pathlib import Path

import numpy as np


def read_internal_field(path):
    """Return the internalField of an ASCII OpenFOAM volScalarField / volVectorField.

    Scalars -> shape (n,), vectors -> shape (n, 3). Handles both `uniform` and
    `nonuniform List<...>` entries.
    """
    text = Path(path).read_text()
    m = re.search(r"internalField\s+(uniform|nonuniform)\s+", text)
    if m is None:
        raise ValueError(f"no internalField in {path}")
    rest = text[m.end():]
    if m.group(1) == "uniform":
        val = rest.split(";", 1)[0].strip()
        if val.startswith("("):
            return np.array([float(v) for v in val.strip("()").split()])[None, :]
        return np.array([float(val)])
    m2 = re.match(r"List<(scalar|vector)>\s*(\d+)\s*\(", rest)
    if m2 is None:
        raise ValueError(f"unsupported internalField format in {path}")
    kind, n = m2.group(1), int(m2.group(2))
    body = rest[m2.end():]
    if kind == "scalar":
        vals = np.array(body.split(")", 1)[0].split(), dtype=float)
        if vals.size != n:
            raise ValueError(f"expected {n} values, got {vals.size}")
        return vals
    end = body.index("\n)")
    vals = np.array(body[:end].replace("(", " ").replace(")", " ").split(), dtype=float)
    if vals.size != 3 * n:
        raise ValueError(f"expected {3 * n} values, got {vals.size}")
    return vals.reshape(n, 3)


def latest_time_dir(case):
    """Largest numeric time directory (excluding 0)."""
    times = []
    for p in Path(case).iterdir():
        try:
            t = float(p.name)
        except ValueError:
            continue
        if p.is_dir() and t > 0:
            times.append((t, p))
    if not times:
        raise FileNotFoundError(f"no solution time directory in {case}")
    return max(times)[1]
