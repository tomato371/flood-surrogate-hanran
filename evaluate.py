"""
evaluate.py - score a trained flood surrogate and plot predictions vs truth.

Loads a checkpoint, runs an autoregressive rollout on held-out scenarios and
reports / plots:
  * h-RMSE(t)        depth error over time (floodplain, metres)
  * CSI(t)           inundation skill over time (wet = depth > thr)
  * volume(t)        total water volume (mass-balance proxy), pred vs true
  * h_max error      peak-depth map error (RMSE + bias)
  * arrival-time MAE first-wet time error over cells that actually flood

Figures (per scenario): h_max true/pred/error maps + metric curves, plus h
field panels at three times. Saved under <out>/.

Defaults to CPU so it never competes with a training run on the GPU.

  python evaluate.py --ckpt runs/phase1/best.pt
  python evaluate.py --ckpt runs/phase1/best.pt --scenarios test3 test19 --out runs/phase1/eval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dataset as D
from model import FloodOperator


# --------------------------------------------------------------------------- #
def load_model(ckpt_path: Path, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck["args"]
    stats = D.NormStats(**ck["stats"])
    static, p, names = _static_and_params()
    # a dataset instance gives us the exact static_tensor / masks used in training
    probe = D.FloodTransitionDataset([_load_one(names[0], static)], static, stats)
    model = FloodOperator(
        probe.static_tensor, probe.floodplain_mask, probe.breach_mask,
        backbone=a.get("backbone", "unet"), base=a.get("base", 32),
        depth=a.get("depth", 4), fno_width=a.get("fno_width", 36),
        fno_modes=a.get("fno_modes", 24), fno_layers=a.get("fno_layers", 4),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, stats, ck, static, p


def _static_and_params():
    names = D.list_scenarios()
    p = D.parse_params(D.DATA_ROOT / names[0] / "data" / "params.txt")
    grid = D.parse_grid(D.DATA_ROOT / names[0] / "grid.txt.used", p["nx"], p["ny"])
    return D.build_static(grid), p, names


def _load_one(name, static):
    xy = np.stack([static.x, static.y], axis=-1)
    return D.preprocess_scenario(D.DATA_ROOT / name, static_xy=xy, rebuild=False)


# --------------------------------------------------------------------------- #
@torch.no_grad()
def rollout_depths(model, sc, stats, fp, device):
    """Return (h_pred, h_true) in metres, shape (NT, nx, ny), dry-clamped."""
    cons = D.to_conservative(sc.states.astype(np.float32))
    true = D.normalize_cons(cons, stats, fp)
    state0 = torch.from_numpy(true[0:1]).to(device)
    forcing = torch.from_numpy(sc.forcing).to(device)
    roll = model.rollout(state0, forcing).float().cpu().numpy()
    h_pred = np.clip(D.denorm_h(roll[:, 0], stats), 0.0, None)
    h_true = np.clip(D.denorm_h(true[:, 0], stats), 0.0, None)
    return h_pred, h_true


def metrics(h_pred, h_true, fp, snap_dt, dx, dy, thr=0.1):
    fpb = fp.astype(bool)
    NT = h_pred.shape[0]
    rmse_t, csi_t, volp, volt = [], [], [], []
    for t in range(NT):
        e = (h_pred[t] - h_true[t])[fpb]
        rmse_t.append(float(np.sqrt(np.mean(e ** 2))))
        pw, tw = h_pred[t][fpb] > thr, h_true[t][fpb] > thr
        tp = np.sum(pw & tw); fpos = np.sum(pw & ~tw); fneg = np.sum(~pw & tw)
        csi_t.append(float(tp / (tp + fpos + fneg + 1e-9)))
        volp.append(float(h_pred[t][fpb].sum() * dx * dy))
        volt.append(float(h_true[t][fpb].sum() * dx * dy))
    # peak depth (h_max) map error
    hmp, hmt = h_pred.max(0), h_true.max(0)
    hmax_rmse = float(np.sqrt(np.mean(((hmp - hmt)[fpb]) ** 2)))
    hmax_bias = float(np.mean((hmp - hmt)[fpb]))
    # arrival time error over cells that truly flood
    def arrival(h):
        wet = h > thr
        idx = np.argmax(wet, axis=0)
        idx[~wet.any(0)] = NT                       # never wet -> NT
        return idx
    ap, at = arrival(h_pred), arrival(h_true)
    flooded = (at < NT) & fpb
    arr_mae = float(np.mean(np.abs(ap[flooded] - at[flooded])) * snap_dt / 60.0) \
        if flooded.any() else float("nan")
    return {
        "h_rmse_t": rmse_t, "csi_t": csi_t, "vol_pred_t": volp, "vol_true_t": volt,
        "h_rmse_mean": float(np.mean(rmse_t)), "csi_final": csi_t[-1],
        "hmax_rmse": hmax_rmse, "hmax_bias": hmax_bias,
        "arrival_mae_min": arr_mae,
        "vol_rel_err_final": float((volp[-1] - volt[-1]) / (volt[-1] + 1e-9)),
    }


# --------------------------------------------------------------------------- #
def _field(ax, a, fp, title, vmin=None, vmax=None, cmap="viridis"):
    m = np.where(fp.astype(bool), a, np.nan)
    cm = plt.get_cmap(cmap).copy(); cm.set_bad("lightgray")
    im = ax.imshow(m.T, origin="lower", cmap=cm, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)


def plot_scenario(name, h_pred, h_true, fp, m, snap_dt, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    NT = h_pred.shape[0]
    hmp, hmt = h_pred.max(0), h_true.max(0)
    vmax = float(np.nanpercentile(hmt[fp.astype(bool)], 99)) or 1.0

    # h_max maps
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    _field(ax[0], hmt, fp, f"{name}  h_max TRUE", 0, vmax)
    _field(ax[1], hmp, fp, "h_max PRED", 0, vmax)
    _field(ax[2], hmp - hmt, fp, "error (pred-true)", -vmax / 2, vmax / 2, cmap="RdBu_r")
    fig.tight_layout(); fig.savefig(out / f"{name}_hmax.png", dpi=110); plt.close(fig)

    # metric curves
    t = np.arange(1, NT + 1) * snap_dt / 60.0
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    ax[0].plot(t, m["h_rmse_t"]); ax[0].set_title("h-RMSE (m)"); ax[0].set_xlabel("min")
    ax[1].plot(t, m["csi_t"]); ax[1].set_title("CSI"); ax[1].set_ylim(0, 1); ax[1].set_xlabel("min")
    ax[2].plot(t, m["vol_true_t"], label="true")
    ax[2].plot(t, m["vol_pred_t"], "--", label="pred")
    ax[2].set_title("water volume (m^3)"); ax[2].legend(); ax[2].set_xlabel("min")
    fig.tight_layout(); fig.savefig(out / f"{name}_curves.png", dpi=110); plt.close(fig)

    # h fields at three times
    ks = [NT // 4, NT // 2, NT - 1]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for j, k in enumerate(ks):
        _field(ax[0, j], h_true[k], fp, f"TRUE t={int(t[k])}min", 0, vmax)
        _field(ax[1, j], h_pred[k], fp, f"PRED t={int(t[k])}min", 0, vmax)
    fig.tight_layout(); fig.savefig(out / f"{name}_fields.png", dpi=110); plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scenarios", nargs="*", default=None,
                    help="default: the checkpoint's test split")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    model, stats, ck, static, p = load_model(ckpt, args.device)
    fp = static.floodplain.astype(np.float32)
    scenarios = args.scenarios or ck.get("split", {}).get("test") or ["test3"]
    out = Path(args.out) if args.out else ckpt.parent / "eval"
    print(f"ckpt={ckpt}  backbone={ck['args'].get('backbone','unet')}  "
          f"scenarios={scenarios}  -> {out}")

    agg = {}
    for name in scenarios:
        sc = _load_one(name, static)
        h_pred, h_true = rollout_depths(model, sc, stats, fp, args.device)
        m = metrics(h_pred, h_true, fp, p["snap_dt"], p["dx"], p["dy"], thr=args.thr)
        plot_scenario(name, h_pred, h_true, fp, m, p["snap_dt"], out)
        agg[name] = {k: v for k, v in m.items() if not k.endswith("_t")}
        print(f"  {name}: h_RMSE={m['h_rmse_mean']:.3f}m  CSI_final={m['csi_final']:.3f}  "
              f"hmax_RMSE={m['hmax_rmse']:.3f}m bias={m['hmax_bias']:+.3f}  "
              f"arrival_MAE={m['arrival_mae_min']:.1f}min  "
              f"vol_err={m['vol_rel_err_final']:+.1%}")

    mean = {k: float(np.nanmean([agg[s][k] for s in agg])) for k in next(iter(agg.values()))}
    print(f"\nMEAN over {len(agg)} scenarios: h_RMSE={mean['h_rmse_mean']:.3f}m  "
          f"CSI_final={mean['csi_final']:.3f}  hmax_RMSE={mean['hmax_rmse']:.3f}m  "
          f"arrival_MAE={mean['arrival_mae_min']:.1f}min")
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"per_scenario": agg, "mean": mean},
                                                 indent=2))
    print(f"figures + metrics.json saved to {out}")


if __name__ == "__main__":
    main()
