"""Main demo: infer the unseen pressure field of steady flow past a cylinder (Re = 40)
from sparse, optionally noisy velocity samples and the steady Navier-Stokes equations.

The network maps (x, y) -> (u, v, p). Loss = velocity data misfit at N_d sensors
+ no-slip on the cylinder wall + steady incompressible Navier-Stokes residuals at
collocation points. No pressure value is ever given to the network; it is compared
with the OpenFOAM pressure only after training (up to the unknown additive constant).

    python scripts/cylinder_pinn.py --n-data 1000 --noise 0.0 --seed 0
    python scripts/cylinder_pinn.py --n-data 1000 --learn-nu      # also infer the viscosity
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
from pinnflow.cylinder import (  # noqa: E402
    WINDOW, collocation, load_reference, pressure_drag, sample_velocity,
)
from pinnflow.nets import MLP, limit_threads, n_params, pick_device, set_seed  # noqa: E402
from pinnflow.physics import ns_steady_residual, rel_l2, rel_l2_gauge  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default=str(ROOT / "data" / "cyl_Re40_M3.npz"))
    ap.add_argument("--n-data", type=int, default=1000)
    ap.add_argument("--noise", type=float, default=0.0, help="noise std as a fraction of U_inf")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-colloc", type=int, default=8000)
    ap.add_argument("--n-annulus", type=int, default=2000)
    ap.add_argument("--n-wall", type=int, default=256)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--adam", type=int, default=10000)
    ap.add_argument("--lbfgs", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w-pde", type=float, default=1.0)
    ap.add_argument("--learn-nu", action="store_true", help="treat nu as an unknown (starts at 2x the true value)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--save-fields", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "cylinder"))
    a = ap.parse_args()

    limit_threads()
    set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = pick_device(a.device)
    dt = torch.float32
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"N{a.n_data}_noise{a.noise:g}_seed{a.seed}" + ("_learnnu" if a.learn_nu else "")

    ref = load_reference(a.ref)
    xy_d, uv_d, _, _ = sample_velocity(ref, a.n_data, a.noise, rng)
    xc, xw = collocation(a.n_colloc, a.n_annulus, a.n_wall, rng)

    T = lambda arr, g=False: torch.tensor(arr, dtype=dt, device=dev, requires_grad=g)  # noqa: E731
    xy_d_t, uv_d_t = T(xy_d), T(uv_d)
    xc_x, xc_y = T(xc[:, :1], True), T(xc[:, 1:2], True)
    xw_t = T(xw)
    ev = T(np.column_stack([ref.x, ref.y]))
    wall_t = T(np.column_stack([ref.wall_x, ref.wall_y]))

    x0, x1, y0, y1 = WINDOW
    net = MLP(2, 3, a.width, a.depth, lb=[x0, y0], ub=[x1, y1]).to(dev, dt)
    params = list(net.parameters())
    if a.learn_nu:
        log_nu = torch.nn.Parameter(torch.tensor(np.log(2.0 * ref.nu), dtype=dt, device=dev))
        params.append(log_nu)
        nu_fn = lambda: torch.exp(log_nu)  # noqa: E731
    else:
        nu_fn = lambda: ref.nu  # noqa: E731

    def uvp(x, y):
        o = net(torch.cat([x, y], dim=1))
        return o[:, 0:1], o[:, 1:2], o[:, 2:3]

    def losses():
        l_data = ((net(xy_d_t)[:, :2] - uv_d_t) ** 2).mean()
        l_wall = (net(xw_t)[:, :2] ** 2).mean()
        rx, ry, rc = ns_steady_residual(uvp, xc_x, xc_y, nu_fn())
        l_pde = (rx**2).mean() + (ry**2).mean() + (rc**2).mean()
        return l_data, l_wall, l_pde

    def evaluate():
        with torch.no_grad():
            o = net(ev).cpu().numpy().astype(float)
            ow = net(wall_t).cpu().numpy().astype(float)
        e = {
            "rel_l2_u": rel_l2(o[:, 0], ref.u),
            "rel_l2_v": rel_l2(o[:, 1], ref.v),
            "rel_l2_p": rel_l2_gauge(o[:, 2], ref.p),
        }
        return e, o, ow

    hist = []
    t0 = time.time()

    def log(it, phase, ld, lw, lp):
        e, _, _ = evaluate()
        nu_now = float(nu_fn()) if a.learn_nu else ref.nu
        hist.append((it, phase, ld, lw, lp, e["rel_l2_u"], e["rel_l2_v"], e["rel_l2_p"], nu_now, time.time() - t0))
        if len(hist) % 4 == 1:
            print(f"{phase:5s} it={it:6d} data={ld:.2e} wall={lw:.2e} pde={lp:.2e} "
                  f"eu={e['rel_l2_u']:.2e} ev={e['rel_l2_v']:.2e} ep={e['rel_l2_p']:.2e} nu={nu_now:.5f} "
                  f"t={time.time() - t0:.0f}s", flush=True)

    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.1 ** (1.0 / max(a.adam, 1)))  # lr -> lr/10
    for it in range(a.adam):
        ld, lw, lp = losses()
        loss = ld + lw + a.w_pde * lp
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % a.log_every == 0:
            log(it, "adam", ld.item(), lw.item(), lp.item())

    lb = torch.optim.LBFGS(params, lr=1.0, max_iter=a.log_every, history_size=50,
                           tolerance_grad=1e-8, tolerance_change=1e-10, line_search_fn="strong_wolfe")
    cache = {}

    def closure():
        lb.zero_grad()
        ld, lw, lp = losses()
        loss = ld + lw + a.w_pde * lp
        loss.backward()
        cache.update(d=ld.item(), w=lw.item(), p=lp.item())
        return loss

    done = 0
    while a.lbfgs > 0 and done < a.lbfgs:
        before = lb.state[lb._params[0]].get("n_iter", 0)
        lb.step(closure)
        done = lb.state[lb._params[0]].get("n_iter", 0)
        if not np.isfinite(cache["d"] + cache["p"]):
            print("L-BFGS diverged (non-finite loss); stopping", flush=True)
            break
        log(a.adam + done, "lbfgs", cache["d"], cache["w"], cache["p"])
        if done - before < a.log_every:
            break
    train_s = time.time() - t0

    e, o, ow = evaluate()
    # gauge: shift the PINN pressure by the least-squares constant over the window
    shift = float(np.mean(o[:, 2] - ref.p))
    cp_ref = 2.0 * (ref.wall_p - ref.p_ref)
    cp_pinn = 2.0 * (ow[:, 2] - shift - ref.p_ref)
    cdp_ref = pressure_drag(ref.wall_x, ref.wall_y, ref.wall_p)
    cdp_pinn = pressure_drag(ref.wall_x, ref.wall_y, ow[:, 2])
    with open(out / f"{tag}_history.csv", "w") as f:
        f.write("iteration,phase,loss_data,loss_wall,loss_pde,rel_l2_u,rel_l2_v,rel_l2_p,nu,seconds\n")
        for row in hist:
            f.write(",".join(str(v) for v in row) + "\n")
    if a.save_fields:
        np.savez_compressed(out / f"{tag}_fields.npz", x=ref.x, y=ref.y, u=o[:, 0], v=o[:, 1], p=o[:, 2] - shift,
                            wall_cp_pinn=cp_pinn, wall_cp_ref=cp_ref, xy_data=xy_d)
        torch.save(net.state_dict(), out / f"{tag}.pt")
    metrics = {
        "case": "cylinder_Re40_hidden_pressure",
        "tag": tag,
        "reference": Path(a.ref).name,
        "window": WINDOW,
        "n_eval_cells": int(ref.x.size),
        "n_data": a.n_data,
        "noise_frac_Uinf": a.noise,
        "seed": a.seed,
        "n_colloc": a.n_colloc + a.n_annulus,
        "n_wall": a.n_wall,
        "net": f"{a.depth}x{a.width} tanh",
        "n_params": n_params(net),
        "adam_iters": a.adam,
        "lbfgs_iters": done,
        "device": str(dev),
        "train_seconds": round(train_s, 1),
        "final_loss_data": cache.get("d", hist[-1][2]),
        "final_loss_pde": cache.get("p", hist[-1][4]),
        **e,
        "wall_cp_max_abs_err": float(np.max(np.abs(cp_pinn - cp_ref))),
        "wall_cp_rms_err": float(np.sqrt(np.mean((cp_pinn - cp_ref) ** 2))),
        "cd_pressure_ref": cdp_ref,
        "cd_pressure_pinn": cdp_pinn,
        "nu_true": ref.nu,
        "nu_inferred": float(nu_fn()) if a.learn_nu else None,
    }
    (out / f"{tag}.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
