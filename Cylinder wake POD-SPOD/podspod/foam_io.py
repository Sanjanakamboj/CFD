"""Minimal reader for OpenFOAM volume fields (internalField only).

Handles ASCII and binary (LSB, 64-bit scalars) files, scalar and vector
fields, and `uniform` values. Enough for the cell-centred fields this project
writes; not a general-purpose OpenFOAM parser.
"""
import re

import numpy as np

_COUNT = re.compile(rb"internalField\s+nonuniform\s+List<(scalar|vector)>\s*(\d+)\s*\(")
_UNIFORM = re.compile(rb"internalField\s+uniform\s+(\([^)]*\)|[-+0-9.eE]+)\s*;")


def read_internal_field(path, n_cells=None):
    """Return the internalField of an OpenFOAM vol field as a numpy array.

    Shape (n_cells,) for scalars and (n_cells, 3) for vectors. A `uniform`
    field needs n_cells to be expanded.
    """
    with open(path, "rb") as f:
        raw = f.read()
    binary = re.search(rb"format\s+binary\s*;", raw[:2000]) is not None

    m = _COUNT.search(raw)
    if m is None:
        u = _UNIFORM.search(raw)
        if u is None:
            raise ValueError(f"no internalField found in {path}")
        vals = np.array(u.group(1).strip(b"()").split(), dtype=float)
        if n_cells is None:
            raise ValueError("uniform field: pass n_cells")
        return np.tile(vals, (n_cells, 1)).squeeze()

    kind, n = m.group(1), int(m.group(2))
    ncomp = 3 if kind == b"vector" else 1
    start = m.end()
    if binary:
        if not re.search(rb"scalar=64", raw[:2000]):
            raise ValueError("only 64-bit binary scalars are supported")
        data = np.frombuffer(raw, dtype="<f8", count=n * ncomp, offset=start)
        if raw[start + 8 * n * ncomp:start + 8 * n * ncomp + 1] != b")":
            raise ValueError(f"binary list in {path} not terminated where expected")
    else:
        end = raw.index(b")\n;", start) if ncomp == 1 else raw.index(b"\n)\n", start)
        body = raw[start:end].replace(b"(", b" ").replace(b")", b" ")
        data = np.array(body.split(), dtype=float)
        if data.size != n * ncomp:
            raise ValueError(f"expected {n * ncomp} values in {path}, got {data.size}")
    return data.reshape(n, ncomp) if ncomp == 3 else data.copy()
