"""
train.py - trainer for the hanran flood surrogate (Phase 1 + Phase 2).

ONE-STEP teacher forcing minimises the one-step error but lets a 71-step rollout
drift (exposure bias). Phase 2 fixes this with multi-step UNROLLED training and the
PUSHFORWARD trick: the model is fed its OWN (detached) prediction as the next
input, so it learns to correct its own error distribution. Optional input NOISE
adds further robustness.

    --window K        unroll K steps per sample (K=1 == pure one-step)
    --pushforward     feed the model's own detached output between steps
                      (otherwise teacher-force from ground truth)
    --noise S         add N(0,S) to the (normalised) input state each step
    --backbone unet|fno
    --device auto|cpu|cuda

Validation is a full autoregressive ROLLOUT from the true initial snapshot over each
held-out scenario's forcing, scored by h-RMSE [m] (floodplain, all steps) and final
inundation CSI (wet = depth > 0.1 m).

Examples
--------
  python train.py --backbone unet --window 2 --pushforward --epochs 40
  python train.py --backbone fno  --window 2 --pushforward --noise 0.02
  python train.py --smoke                              # quick end-to-end check

NOTE: current data is from the BUGGY simulator (self-consistent as a discrete
operator, not the intended physics). Regenerate + clear cache, then rerun.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import dataset as D
from model import FloodOperator, count_params


def resolve_device(choice: str) -> str:
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return choice


def load_static():
    names = D.list_scenarios()
    p = D.parse_params(D.DATA_ROOT / names[0] / "data" / "params.txt")
    grid = D.parse_grid(D.DATA_ROOT / names[0] / "grid.txt.used", p["nx"], p["ny"])
    return D.build_static(grid), p, names


def load_scenarios(names, xy):
    return [D.preprocess_scenario(D.DATA_ROOT / n, static_xy=xy, rebuild=False)
            for n in names]


def scenario_true_norm(sc, stats, fp) -> np.ndarray:
    cons = D.to_conservative(sc.states.astype(np.float32))
    return D.normalize_cons(cons, stats, fp)


def masked_huber(pred, y, fpmask, beta=1.0):
    l = F.smooth_l1_loss(pred, y, reduction="none", beta=beta)
    denom = fpmask.sum() * pred.shape[0] * pred.shape[1] + 1e-8
    return (l * fpmask).sum() / denom


@torch.no_grad()
def evaluate(model, scenarios, stats, fp, device, thr=0.1, max_scn=None):
    model.eval()
    fpb = fp.astype(bool)
    rmses, csis = [], []
    for sc in scenarios[:max_scn]:
        true = scenario_true_norm(sc, stats, fp)
        state0 = torch.from_numpy(true[0:1]).to(device)
        forcing = torch.from_numpy(sc.forcing).to(device)
        roll = model.rollout(state0, forcing).float().cpu().numpy()
        h_pred = np.clip(D.denorm_h(roll[:, 0], stats), 0.0, None)
        h_true = np.clip(D.denorm_h(true[:, 0], stats), 0.0, None)
        err = (h_pred - h_true)[:, fpb]
        rmses.append(float(np.sqrt(np.mean(err ** 2))))
        pw, tw = h_pred[-1][fpb] > thr, h_true[-1][fpb] > thr
        tp = np.sum(pw & tw); fpos = np.sum(pw & ~tw); fneg = np.sum(~pw & tw)
        csis.append(float(tp / (tp + fpos + fneg + 1e-9)))
    return float(np.mean(rmses)), float(np.mean(csis))


def train_step(model, states, forcing, fpmask, window, pushforward, noise):
    """Unrolled multi-step loss with optional pushforward + input noise."""
    x = states[:, 0]
    loss = 0.0
    for k in range(window):
        if noise > 0:
            x = (x + noise * torch.randn_like(x)) * fpmask
        pred = model(x, forcing[:, k:k + 2])
        loss = loss + masked_huber(pred, states[:, k + 1], fpmask)
        x = pred.detach() if pushforward else states[:, k + 1]
    return loss / window


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--backbone", choices=["unet", "fno"], default="unet")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--base", type=int, default=32)            # unet
    ap.add_argument("--depth", type=int, default=4)            # unet
    ap.add_argument("--fno-width", type=int, default=36)
    ap.add_argument("--fno-modes", type=int, default=24)
    ap.add_argument("--fno-layers", type=int, default=4)
    ap.add_argument("--window", type=int, default=1)
    ap.add_argument("--pushforward", action="store_true")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--val-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="cap #scenarios (0=all)")
    ap.add_argument("--out", type=str, default="runs/phase1")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.batch, args.base = 2, 2, 16

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    static, p, all_names = load_static()
    xy = np.stack([static.x, static.y], axis=-1)
    fp = static.floodplain.astype(np.float32)

    names = (all_names[:8] if args.smoke else
             all_names[:args.limit] if args.limit else all_names)
    split = D.scenario_split(names, seed=args.seed)
    print(f"device={device}  backbone={args.backbone}  window={args.window} "
          f"pushforward={args.pushforward} noise={args.noise}  "
          f"train={len(split['train'])} val={len(split['val'])}")

    train_scn = load_scenarios(split["train"], xy)
    val_scn = load_scenarios(split["val"], xy)
    stats = D.compute_norm_stats(train_scn, static, eps=p["eps"])

    train_ds = D.FloodTransitionDataset(train_scn, static, stats, eps=p["eps"],
                                        window=args.window)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                        num_workers=0, drop_last=True)

    model = FloodOperator(train_ds.static_tensor, train_ds.floodplain_mask,
                          train_ds.breach_mask, backbone=args.backbone,
                          base=args.base, depth=args.depth, fno_width=args.fno_width,
                          fno_modes=args.fno_modes, fno_layers=args.fno_layers).to(device)
    fpmask = model.fpmask
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"model: {count_params(model)/1e6:.2f}M params  "
          f"samples/epoch={len(train_ds)}  steps/epoch={len(loader)}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for batch in loader:
            states = batch["states"].to(device, non_blocking=True)
            forcing = batch["forcing"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device, enabled=use_amp):
                loss = train_step(model, states, forcing, fpmask,
                                  args.window, args.pushforward, args.noise)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run += loss.item()
        sched.step()
        tr = run / max(1, len(loader))

        msg = f"ep {ep:3d}/{args.epochs}  train_huber={tr:.4f}  ({time.time()-t0:.0f}s)"
        if ep % args.val_every == 0 or ep == args.epochs:
            rmse, csi = evaluate(model, val_scn, stats, fp, device,
                                 max_scn=2 if args.smoke else None)
            msg += f"  | val h_RMSE={rmse:.3f} m  CSI={csi:.3f}"
            if rmse < best:
                best = rmse
                torch.save({"model": model.state_dict(), "stats": stats.to_dict(),
                            "args": vars(args), "split": split},
                           out_dir / "best.pt")
                msg += "  *"
        print(msg, flush=True)

    print(f"\nDONE in {time.time()-t0:.0f}s. best val h_RMSE={best:.3f} m "
          f"-> {out_dir/'best.pt'}")


if __name__ == "__main__":
    main()
