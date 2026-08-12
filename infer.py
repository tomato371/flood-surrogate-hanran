"""
infer.py - run the trained surrogate as a fast flood emulator.

Given ONLY a hydrograph (tidal.txt) + a checkpoint, autoregress the full
h,u,v(x,y,t) evolution - no simulator needed - and report the wall-clock speedup
over the ~1900 s C++ run. Optionally export to the simulator's out/k.txt format
for drop-in comparison in existing tools.

  python infer.py --ckpt runs/phase1/best.pt --tidal "<.../test3/data/tidal.txt>"
  python infer.py --ckpt runs/phase1/best.pt --tidal <...> --init-from test3   # compare
  python infer.py --ckpt runs/phase1/best.pt --tidal <...> --export-txt --device cuda

Initial condition: 'dry' (default) starts from a zero-depth domain (the true t=0
state, forcing ramps from ~0). --init-from <scenario> instead starts from that
scenario's first true snapshot (useful to compare against a known run).

NOTE: trained on BUGGY-simulator data; emulates that operator until the data is
regenerated. Physics caveats apply.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import dataset as D
from evaluate import load_model, _load_one

SIM_SECONDS = 1664.0  # measured C++ runtime for one case (buggy build; fixed ~1900s)


def denorm_uv(roll: np.ndarray, h: np.ndarray, stats, eps=1e-3):
    """Conservative normalised (hu,hv) -> velocities u,v (m/s)."""
    hu = roll[:, 1] * stats.hu_std
    hv = roll[:, 2] * stats.hv_std
    safe = np.maximum(h, eps)
    u = np.where(h > eps, hu / safe, 0.0)
    v = np.where(h > eps, hv / safe, 0.0)
    return u.astype(np.float32), v.astype(np.float32)


def export_txt(out_dir: Path, x, y, h, u, v, fp):
    """Write out/k.txt (x y h u v), i-outer/j-inner, matching the simulator."""
    import pandas as pd
    out_dir.mkdir(parents=True, exist_ok=True)
    xf, yf = x.reshape(-1), y.reshape(-1)
    for k in range(h.shape[0]):
        df = pd.DataFrame({"x": xf, "y": yf, "h": h[k].reshape(-1),
                           "u": u[k].reshape(-1), "v": v[k].reshape(-1)})
        df.to_csv(out_dir / f"{k+1}.txt", sep=" ", header=False, index=False,
                  float_format="%.6g")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tidal", required=True, help="path to a tidal.txt hydrograph")
    ap.add_argument("--init-from", default=None, help="scenario name for the initial state")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--export-txt", action="store_true")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    model, stats, ck, static, p = load_model(ckpt, args.device)
    fp = static.floodplain.astype(np.float32)
    nx, ny = static.nx, static.ny

    # forcing from the supplied hydrograph
    times_sec, vals = D.parse_tidal(Path(args.tidal))
    forcing = D.forcing_series(times_sec, vals[0], p)               # (NT,)

    # initial state (normalised conservative)
    if args.init_from:
        sc = _load_one(args.init_from, static)
        init = D.normalize_cons(D.to_conservative(sc.states[0:1].astype(np.float32)),
                                stats, fp)[0]
    else:
        dry = np.zeros((3, nx, ny), np.float32)
        init = D.normalize_cons(dry, stats, fp)                     # dry != 0 after norm

    state0 = torch.from_numpy(init[None]).to(args.device)
    forcing_t = torch.from_numpy(forcing).to(args.device)

    t0 = time.time()
    roll = model.rollout(state0, forcing_t).float().cpu().numpy()   # (NT,3,nx,ny)
    dt = time.time() - t0

    fpb = fp.astype(bool)
    h = np.clip(D.denorm_h(roll[:, 0], stats), 0.0, None) * fpb   # 0 off floodplain
    u, v = denorm_uv(roll, h, stats, eps=p["eps"])                # 0 where h<=eps
    print(f"emulated {roll.shape[0]} steps in {dt:.2f} s on {args.device}  "
          f"(~{SIM_SECONDS/max(dt,1e-3):.0f}x vs simulator)")
    print(f"  h_max={h.max():.2f} m  final wet cells={int((h[-1][fpb]>0.1).sum()):,}  "
          f"final volume={float(h[-1][fpb].sum()*p['dx']*p['dy']):.3e} m^3")

    out = Path(args.out) if args.out else ckpt.parent / "infer"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "prediction.npz", h=h.astype(np.float16),
                        u=u.astype(np.float16), v=v.astype(np.float16),
                        forcing=forcing, x=static.x, y=static.y)
    print(f"  saved {out/'prediction.npz'}")
    if args.export_txt:
        te = time.time()
        export_txt(out / "out", static.x, static.y, h, u, v, fp)
        print(f"  exported out/1..{h.shape[0]}.txt in {time.time()-te:.0f}s")


if __name__ == "__main__":
    main()
