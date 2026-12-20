"""Minimal readers for OpenFOAM output (ASCII or binary fields, function-object .dat files).

Only what this project needs: volume fields written by OpenFOAM v2512
(``internalField`` + ``boundaryField`` with ``value`` entries) and the
whitespace-separated ``.dat`` files of function objects.
"""
import glob
import os
import re

import numpy as np

NCOMP = {"scalar": 1, "vector": 3, "symmTensor": 6, "tensor": 9, "sphericalTensor": 1}
_WS = re.compile(rb"\s*")
_WORD = re.compile(rb"\s*([A-Za-z_][\w:.<>\-\"]*)")


def _skip_ws_comments(data, pos):
    while True:
        pos = _WS.match(data, pos).end()
        if data.startswith(b"//", pos):
            pos = data.index(b"\n", pos) + 1
        elif data.startswith(b"/*", pos):
            pos = data.index(b"*/", pos) + 2
        else:
            return pos


def _parse_value(data, pos, binary):
    """Parse ``uniform X`` or ``nonuniform List<T> N (...)`` starting at pos.
    Returns (array or None, position after the terminating ';')."""
    pos = _skip_ws_comments(data, pos)
    if data.startswith(b"uniform", pos):
        end = data.index(b";", pos)
        txt = data[pos + 7:end].decode().replace("(", " ").replace(")", " ")
        return np.array([float(t) for t in txt.split()]), end + 1
    if not data.startswith(b"nonuniform", pos):
        end = data.index(b";", pos)
        return None, end + 1
    m = re.compile(rb"nonuniform\s+List<(\w+)>\s*(\d+)\s*").match(data, pos)
    typ, n = m.group(1).decode(), int(m.group(2))
    nc = NCOMP[typ]
    pos = m.end()
    if n == 0 or data[pos:pos + 1] != b"(":
        # "0()" or the like
        end = data.index(b";", pos)
        return np.zeros((0, nc)) if nc > 1 else np.zeros(0), end + 1
    pos += 1
    if binary:
        nbytes = n * nc * 8
        arr = np.frombuffer(data[pos:pos + nbytes], dtype="<f8").copy()
        pos += nbytes
        pos = data.index(b";", pos) + 1
    else:
        end = data.index(b";", pos)
        body = data[pos:end].decode()
        body = body[:body.rstrip().rfind(")")]
        arr = np.array(body.replace("(", " ").replace(")", " ").split(), dtype=float)
        pos = end + 1
    return (arr.reshape(n, nc) if nc > 1 else arr), pos


def read_field(path):
    """Read an OpenFOAM vol*Field file. Returns dict with 'internal' (array)
    and 'patches' {name: array, uniform array or None}."""
    data = open(path, "rb").read()
    hdr = data[:data.index(b"}") + 1].decode("latin1")
    binary = re.search(r"format\s+binary", hdr) is not None
    i = data.index(b"internalField", data.index(b"}") + 1)
    internal, pos = _parse_value(data, i + len(b"internalField"), binary)
    patches = {}
    j = data.find(b"boundaryField", pos)
    if j < 0:
        return dict(internal=internal, patches=patches)
    pos = data.index(b"{", j) + 1
    while True:
        pos = _skip_ws_comments(data, pos)
        if data[pos:pos + 1] == b"}":
            break
        m = _WORD.match(data, pos)
        name = m.group(1).decode().strip('"')
        pos = data.index(b"{", m.end()) + 1
        val = None
        while True:
            pos = _skip_ws_comments(data, pos)
            if data[pos:pos + 1] == b"}":
                pos += 1
                break
            m = _WORD.match(data, pos)
            key = m.group(1).decode()
            pos = m.end()
            q = _skip_ws_comments(data, pos)
            if data.startswith(b"uniform", q) or data.startswith(b"nonuniform", q):
                arr, pos = _parse_value(data, q, binary)
                if key == "value":
                    val = arr
            else:
                pos = data.index(b";", pos) + 1
        patches[name] = val
    return dict(internal=internal, patches=patches)


def read_dat(pattern):
    """Read and concatenate function-object .dat files matching a glob pattern
    (one per restart time directory). Later files override overlapping times."""
    files = sorted(glob.glob(pattern), key=lambda f: float(os.path.basename(os.path.dirname(f))))
    if not files:
        raise FileNotFoundError(pattern)
    chunks = []
    for f in files:
        rows = []
        with open(f) as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                line = line.replace("(", " ").replace(")", " ")
                try:
                    rows.append([float(t) for t in line.split()])
                except ValueError:
                    continue
        if rows:
            ncol = min(len(r) for r in rows)
            chunks.append(np.array([r[:ncol] for r in rows]))
    out = chunks[0]
    for c in chunks[1:]:
        out = out[out[:, 0] < c[0, 0]]
        ncol = min(out.shape[1], c.shape[1])
        out = np.vstack([out[:, :ncol], c[:, :ncol]])
    return out


def dat_header(pattern):
    f = sorted(glob.glob(pattern))[0]
    hdr = None
    with open(f) as fh:
        for line in fh:
            if line.startswith("# Time"):
                hdr = line[1:].split()
            elif not line.startswith("#"):
                break
    return hdr
