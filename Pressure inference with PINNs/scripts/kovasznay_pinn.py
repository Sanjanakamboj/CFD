"""Sanity case with an exact answer: hidden-pressure inference for Kovasznay flow.

Kovasznay (1948) flow is an exact steady Navier-Stokes solution, so the pressure that
the PINN infers from velocity samples can be checked against a formula instead of a
CFD solution. Same loss as the cylinder case (velocity data + steady NS residual),
no boundary conditions and no pressure data.

    python scripts/kovasznay_pinn.py --n-data 500 --seed 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinnflow.nets import MLP, limit_threads, n_params, pick_device, set_seed  # noqa: E402
from pinnflow.physics import kovasznay, ns_steady_residual, rel_l2, rel_l2_gauge  # noqa: E402

LB, UB = [-0.5, -0.5], [1.0, 1.5]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--re", type=float, default=40.0)
    ap.add_argument("--n-data", type=int, default=500)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--n-colloc", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adam", type=int, default=10000)
    ap.add_argument("--lbfgs", type=int, default=3000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=str(ROOT / "results" / "kovasznay"))
    a = ap.parse_args()

    limit_threads()
    set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev, dt = pick_device(a.device), torch.float32
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nu = 1.0 / a.re

    xd = rng.uniform(LB, UB, size=(a.n_data, 2))
    ud, vd, _ = kovasznay(xd[:, 0], xd[:, 1], a.re)
    uvd = np.column_stack([ud, vd]) + a.noise * rng.standard_normal((a.n_data, 2))
    xc = rng.uniform(LB, UB, size=(a.n_colloc, 2))
    gx, gy = np.meshgrid(np.linspace(LB[0], UB[0], 151), np.linspace(LB[1], UB[1], 201))
    ue, ve, pe = kovasznay(gx.ravel(), gy.ravel(), a.re)

    T = lambda arr, g=False: torch.tensor(arr, dtype=dt, device=dev, requires_grad=g)  # noqa: E731
    xd_t, uvd_t = T(xd), T(uvd)
    cx, cy = T(xc[:, :1], True), T(xc[:, 1:], True)
    ev = T(np.column_stack([gx.ravel(), gy.ravel()]))
    net = MLP(2, 3, 50, 5, LB, UB).to(dev, dt)

    def uvp(x, y):
        o = net(torch.cat([x, y], 1))
        return o[:, :1], o[:, 1:2], o[:, 2:3]

    def loss_fn():
        ld = ((net(xd_t)[:, :2] - uvd_t) ** 2).mean()
        rx, ry, rc = ns_steady_residual(uvp, cx, cy, nu)
        lp = (rx**2).mean() + (ry**2).mean() + (rc**2).mean()
        return ld, lp

    t0 = time.time()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.1 ** (1.0 / a.adam))
    for it in range(a.adam):
        ld, lp = loss_fn()
        opt.zero_grad()
        (ld + lp).backward()
        opt.step()
        sched.step()
    lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=a.lbfgs, history_size=50,
                           tolerance_grad=1e-8, tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad()
        ld, lp = loss_fn()
        (ld + lp).backward()
        return ld + lp

    if a.lbfgs:
        lb.step(closure)
    n_lb = lb.state[lb._params[0]].get("n_iter", 0)
    with torch.no_grad():
        o = net(ev).cpu().numpy().astype(float)
    ld, lp = loss_fn()
    m = {
        "case": "kovasznay_hidden_pressure",
        "re": a.re,
        "n_data": a.n_data,
        "noise_frac": a.noise,
        "seed": a.seed,
        "n_colloc": a.n_colloc,
        "net": "5x50 tanh",
        "n_params": n_params(net),
        "adam_iters": a.adam,
        "lbfgs_iters": n_lb,
        "device": str(dev),
        "train_seconds": round(time.time() - t0, 1),
        "final_loss_data": ld.item(),
        "final_loss_pde": lp.item(),
        "rel_l2_u": rel_l2(o[:, 0], ue),
        "rel_l2_v": rel_l2(o[:, 1], ve),
        "rel_l2_p": rel_l2_gauge(o[:, 2], pe),
        "eval_grid": "151 x 201 uniform grid on [-0.5, 1] x [-0.5, 1.5]",
    }
    tag = f"N{a.n_data}_noise{a.noise:g}_seed{a.seed}"
    (out / f"{tag}.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
