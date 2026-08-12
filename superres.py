"""
superres.py - DEM-conditioned spatial downscaler (super-resolution) for the flood
surrogate, built and validated NOW on existing data via a 125m -> 25m proxy.

Why a proxy?  Faithful 25 m -> 5 m super-resolution needs the 5 m terrain (the fine
DEM carries the sub-grid channels/barriers that create fine-scale flooding). Without
a 5 m DEM we instead treat the existing 25 m fields as the "fine" truth and a 5x
block-averaged version as the "coarse" input, i.e. learn 125 m -> 25 m. This builds
and measures the exact machinery; once a 5 m DEM + a few 5 m runs exist, the SAME
code does 25 m -> 5 m (just point it at the 5 m cache and DEM).

Task (per snapshot, NOT autoregressive):
    (coarse field upsampled to fine grid  +  fine static DEM/manning/masks)
        -> fine field        [residual over the coarse, floodplain-masked]

The fine DEM is the crucial input: it is what lets the model add real
terrain-driven detail the coarse field cannot contain. The model must beat the
bicubic baseline (= the upsampled coarse field itself).

  python superres.py --backbone unet --epochs 30
  python superres.py --backbone fno --ratio 5 --smoke
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import dataset as D
from model import build_backbone, count_params


def coarsen(field: torch.Tensor, r: int) -> torch.Tensor:
    """Degrade (C,H,W) to ~1/r resolution and upsample back to (H,W) (bilinear)."""
    x = field.unsqueeze(0)
    low = F.avg_pool2d(x, kernel_size=r, stride=r, ceil_mode=True)
    up = F.interpolate(low, size=field.shape[-2:], mode="bilinear", align_corners=False)
    return up[0]


class SRDataset(Dataset):
    """Per-snapshot (coarse, fine) pairs in normalised conservative variables."""

    def __init__(self, scenarios, static, stats, ratio=5, eps=1e-3, clip=10.0):
        self.scn = list(scenarios)
        self.static = static
        self.stats = stats
        self.ratio = ratio
        self.clip = clip
        self._fp = static.floodplain.astype(np.float32)
        self.index = [(si, k) for si, sc in enumerate(self.scn) for k in range(sc.NT)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, k = self.index[i]
        sc = self.scn[si]
        fine = D.normalize_cons(D.to_conservative(sc.states[k]), self.stats,
                                self._fp, self.clip)            # (3,nx,ny)
        fine_t = torch.from_numpy(fine)
        coarse_t = coarsen(fine_t, self.ratio)
        return {"coarse": coarse_t, "fine": fine_t}


class Downscaler(nn.Module):
    """(coarse field + fine static) -> fine field, residual over coarse + fp mask."""

    def __init__(self, static_tensor, floodplain_mask, backbone="unet", **kw):
        super().__init__()
        self.register_buffer("static", static_tensor.float())
        self.register_buffer("fpmask", floodplain_mask.float().unsqueeze(0))
        in_ch = 3 + static_tensor.shape[0]
        self.net = build_backbone(backbone, in_ch, **kw)

    def forward(self, coarse):
        B = coarse.shape[0]
        st = self.static.unsqueeze(0).expand(B, -1, -1, -1)
        x = torch.cat([coarse, st], dim=1)
        return (coarse + self.net(x)) * self.fpmask


def masked_huber(pred, y, fpmask, beta=1.0):
    l = F.smooth_l1_loss(pred, y, reduction="none", beta=beta)
    return (l * fpmask).sum() / (fpmask.sum() * pred.shape[0] * pred.shape[1] + 1e-8)


@torch.no_grad()
def evaluate(model, loader, stats, fpmask, device, thr=0.1):
    """Return (model h-RMSE, bicubic h-RMSE, model CSI) in metres, fine resolution."""
    model.eval()
    se_m = se_b = n = 0.0
    tp = fp_ = fn = 0
    hstd, hmean = stats.h_std, stats.h_mean
    fpb = fpmask[0].bool().cpu().numpy()
    for b in loader:
        coarse = b["coarse"].to(device); fine = b["fine"].to(device)
        pred = model(coarse)
        hp = np.clip((pred[:, 0].cpu().numpy() * hstd + hmean), 0, None)
        hb = np.clip((coarse[:, 0].cpu().numpy() * hstd + hmean), 0, None)
        ht = np.clip((fine[:, 0].cpu().numpy() * hstd + hmean), 0, None)
        m = fpb[None]
        se_m += float(((hp - ht) ** 2 * m).sum()); se_b += float(((hb - ht) ** 2 * m).sum())
        n += float(m.sum() * coarse.shape[0])
        pw, tw = (hp > thr) & m, (ht > thr) & m
        tp += int((pw & tw).sum()); fp_ += int((pw & ~tw).sum()); fn += int((~pw & tw).sum())
    return (np.sqrt(se_m / n), np.sqrt(se_b / n), tp / (tp + fp_ + fn + 1e-9))


def save_figure(model, va_scn, static, stats, ratio, device, out: Path):
    """4-panel figure: coarse input | downscaled pred | true | error (one val snap)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sc = va_scn[0]; k = sc.NT * 3 // 4
    fp = static.floodplain.astype(np.float32); fpb = fp.astype(bool)
    fine = D.normalize_cons(D.to_conservative(sc.states[k]), stats, fp)
    coarse_t = coarsen(torch.from_numpy(fine), ratio)
    with torch.no_grad():
        pred = model(coarse_t[None].to(device))[0, 0].cpu().numpy()
    den = lambda a: np.clip(a * stats.h_std + stats.h_mean, 0, None) * fp
    hc, hp, ht = den(coarse_t[0].numpy()), den(pred), den(fine[0])
    vmax = float(np.nanpercentile(ht[fpb], 99)) or 1.0

    def panel(ax, a, t, cmap="viridis", vmin=0, vm=vmax):
        m = np.where(fpb, a, np.nan); cm = plt.get_cmap(cmap).copy(); cm.set_bad("lightgray")
        im = ax.imshow(m.T, origin="lower", cmap=cm, vmin=vmin, vmax=vm, aspect="auto")
        ax.set_title(t, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    panel(ax[0], hc, f"coarse {25*ratio}m (input)"); panel(ax[1], hp, "downscaled 25m (pred)")
    panel(ax[2], ht, "true 25m"); panel(ax[3], hp - ht, "error", "RdBu_r", -vmax / 2, vmax / 2)
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out / "example.png", dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--backbone", choices=["unet", "fno"], default="unet")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--fno-width", type=int, default=32)
    ap.add_argument("--fno-modes", type=int, default=24)
    ap.add_argument("--fno-layers", type=int, default=4)
    ap.add_argument("--ratio", type=int, default=5, help="coarsening factor (25m*5=125m)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="runs/superres")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.batch, args.base = 1, 4, 8

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) \
        else ("cpu" if args.device == "auto" else args.device)
    names = D.list_scenarios()
    p = D.parse_params(D.DATA_ROOT / names[0] / "data" / "params.txt")
    grid = D.parse_grid(D.DATA_ROOT / names[0] / "grid.txt.used", p["nx"], p["ny"])
    static = D.build_static(grid)
    xy = np.stack([static.x, static.y], axis=-1)
    use = (names[:8] if args.smoke else names[:args.limit] if args.limit else names)
    split = D.scenario_split(use, seed=0)
    print(f"device={device}  backbone={args.backbone}  ratio={args.ratio} "
          f"(25m*{args.ratio}={25*args.ratio}m -> 25m)  "
          f"train={len(split['train'])} val={len(split['val'])}")

    tr_scn = [D.preprocess_scenario(D.DATA_ROOT / n, static_xy=xy) for n in split["train"]]
    va_scn = [D.preprocess_scenario(D.DATA_ROOT / n, static_xy=xy) for n in split["val"]]
    stats = D.compute_norm_stats(tr_scn, static, eps=p["eps"])
    base_ds = D.FloodTransitionDataset(tr_scn, static, stats)        # for static_tensor/masks

    tr = DataLoader(SRDataset(tr_scn, static, stats, args.ratio), batch_size=args.batch,
                    shuffle=True, drop_last=True)
    va = DataLoader(SRDataset(va_scn, static, stats, args.ratio), batch_size=args.batch)

    model = Downscaler(base_ds.static_tensor, base_ds.floodplain_mask,
                       backbone=args.backbone, base=args.base, fno_width=args.fno_width,
                       fno_modes=args.fno_modes, fno_layers=args.fno_layers).to(device)
    fpmask = model.fpmask
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"model: {count_params(model)/1e6:.2f}M  pairs/epoch={len(tr.dataset)}")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    best = float("inf"); t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); run = 0.0
        for b in tr:
            coarse = b["coarse"].to(device); fine = b["fine"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device, enabled=use_amp):
                loss = masked_huber(model(coarse), fine, fpmask)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item()
        rmse_m, rmse_b, csi = evaluate(model, va, stats, fpmask, device)
        gain = 100 * (1 - rmse_m / (rmse_b + 1e-9))
        msg = (f"ep {ep:3d}/{args.epochs}  loss={run/len(tr):.4f}  "
               f"val h-RMSE: model={rmse_m:.4f} bicubic={rmse_b:.4f} "
               f"({gain:+.0f}% vs bicubic)  CSI={csi:.3f}  ({time.time()-t0:.0f}s)")
        if rmse_m < best:
            best = rmse_m
            torch.save({"model": model.state_dict(), "stats": stats.to_dict(),
                        "args": vars(args)}, out / "best.pt")
            msg += "  *"
        print(msg, flush=True)
    print(f"\nDONE in {time.time()-t0:.0f}s. best model h-RMSE={best:.4f} m "
          f"(bicubic={rmse_b:.4f} m) -> {out/'best.pt'}")
    try:
        save_figure(model, va_scn, static, stats, args.ratio, device, out)
        print(f"saved example figure -> {out/'example.png'}")
    except Exception as e:
        print(f"[warn] figure skipped: {e}")


if __name__ == "__main__":
    main()
