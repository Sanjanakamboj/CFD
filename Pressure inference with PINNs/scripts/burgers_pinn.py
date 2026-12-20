"""Warm-up: forward PINN for the 1D viscous Burgers equation (Raissi et al. 2019 set-up).

Trains u_theta(x, t) on N_u initial/boundary values plus the PDE residual at N_f
collocation points, then compares with the exact Cole-Hopf solution on the
256 x 100 grid. Writes results/burgers_seed<seed>.json, _history.csv and _pred.npy.

    python scripts/burgers_pinn.py --seed 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinnflow.burgers_ref import NU, cole_hopf_grid, raissi_grid  # noqa: E402
from pinnflow.nets import MLP, limit_threads, n_params, pick_device, set_seed  # noqa: E402
from pinnflow.physics import burgers_residual, rel_l2  # noqa: E402


def build_data(n_u, n_f, seed):
    """Initial/boundary training points and Latin-hypercube collocation points."""
    rng = np.random.default_rng(seed)
    x, t = raissi_grid()
    ic = np.column_stack([x, np.zeros_like(x), -np.sin(np.pi * x)])
    bc = np.concatenate(
        [np.column_stack([np.full_like(t, s), t, np.zeros_like(t)]) for s in (-1.0, 1.0)]
    )
    pool = np.concatenate([ic, bc])
    xu = pool[rng.choice(len(pool), n_u, replace=False)]
    lhs = qmc.LatinHypercube(d=2, seed=seed).random(n_f)
    xf = np.column_stack([-1.0 + 2.0 * lhs[:, 0], lhs[:, 1]])
    xf = np.concatenate([xf, xu[:, :2]])  # as in Raissi et al.
    return xu, xf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-u", type=int, default=100)
    ap.add_argument("--n-f", type=int, default=10000)
    ap.add_argument("--width", type=int, default=20)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--adam", type=int, default=1000, help="Adam iterations before L-BFGS")
    ap.add_argument("--lbfgs", type=int, default=20000, help="max L-BFGS iterations")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()

    limit_threads()
    set_seed(a.seed)
    dev, dt = pick_device(a.device), getattr(torch, a.dtype)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"burgers_seed{a.seed}"

    # reference solution on the evaluation grid
    xg, tg = raissi_grid()
    u_ref = cole_hopf_grid(xg, tg)  # (100, 256)
    T, X = np.meshgrid(tg, xg, indexing="ij")
    grid = torch.tensor(np.column_stack([X.ravel(), T.ravel()]), dtype=dt, device=dev)

    xu, xf = build_data(a.n_u, a.n_f, a.seed)
    tu = torch.tensor(xu, dtype=dt, device=dev)
    xf_t = torch.tensor(xf[:, :1], dtype=dt, device=dev, requires_grad=True)
    tf_t = torch.tensor(xf[:, 1:2], dtype=dt, device=dev, requires_grad=True)

    net = MLP(2, 1, a.width, a.depth, lb=[-1.0, 0.0], ub=[1.0, 1.0]).to(dev, dt)

    def u_fn(x, t):
        return net(torch.cat([x, t], dim=1))

    def losses():
        mse_u = ((net(tu[:, :2]) - tu[:, 2:3]) ** 2).mean()
        mse_f = (burgers_residual(u_fn, xf_t, tf_t, NU) ** 2).mean()
        return mse_u, mse_f

    def l2_now():
        with torch.no_grad():
            pred = net(grid).cpu().numpy().reshape(u_ref.shape)
        return rel_l2(pred, u_ref), pred

    hist = []

    def log(it, phase, mse_u, mse_f):
        err, _ = l2_now()
        hist.append((it, phase, float(mse_u), float(mse_f), err, time.time() - t0))
        if len(hist) % 20 == 1:
            print(f"{phase:5s} it={it:6d} mse_u={float(mse_u):.3e} mse_f={float(mse_f):.3e} relL2={err:.3e}", flush=True)

    t0 = time.time()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for it in range(a.adam):
        mse_u, mse_f = losses()
        loss = mse_u + mse_f
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % a.log_every == 0:
            log(it, "adam", mse_u.item(), mse_f.item())

    lb = torch.optim.LBFGS(
        net.parameters(), lr=1.0, max_iter=a.log_every, max_eval=None, history_size=50,
        tolerance_grad=1e-9 if a.dtype == "float64" else 1e-7,
        tolerance_change=1e-12 if a.dtype == "float64" else 1e-9,
        line_search_fn="strong_wolfe",
    )
    cache = {}

    def closure():
        lb.zero_grad()
        mse_u, mse_f = losses()
        loss = mse_u + mse_f
        loss.backward()
        cache["u"], cache["f"] = mse_u.item(), mse_f.item()
        return loss

    done = 0
    while done < a.lbfgs:
        before = lb.state[lb._params[0]].get("n_iter", 0)
        lb.step(closure)
        after = lb.state[lb._params[0]].get("n_iter", 0)
        done = after
        log(a.adam + done, "lbfgs", cache["u"], cache["f"])
        if after - before < a.log_every:  # L-BFGS stopped on its tolerances
            break
    train_s = time.time() - t0

    err, pred = l2_now()
    np.save(out / f"{tag}_pred.npy", pred.astype(np.float32))
    with open(out / f"{tag}_history.csv", "w") as f:
        f.write("iteration,phase,mse_u,mse_f,rel_l2,seconds\n")
        for row in hist:
            f.write(",".join(str(v) for v in row) + "\n")
    torch.save(net.state_dict(), out / f"{tag}.pt")
    metrics = {
        "case": "burgers_forward",
        "seed": a.seed,
        "nu": NU,
        "n_u": a.n_u,
        "n_f": a.n_f,
        "net": f"{a.depth}x{a.width} tanh",
        "n_params": n_params(net),
        "adam_iters": a.adam,
        "lbfgs_iters": done,
        "device": str(dev),
        "dtype": a.dtype,
        "train_seconds": round(train_s, 1),
        "final_mse_u": cache.get("u"),
        "final_mse_f": cache.get("f"),
        "rel_l2_u": err,
        "max_abs_err": float(np.abs(pred - u_ref).max()),
        "eval_grid": "256 x 100 (x in [-1,1], t = 0..0.99)",
        "reference": "Cole-Hopf quadrature (cross-checked against a Fourier spectral solver)",
    }
    (out / f"{tag}.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
