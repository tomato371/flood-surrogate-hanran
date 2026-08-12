"""
model.py - autoregressive grid operators for the hanran flood surrogate.

FloodOperator wraps a backbone network (U-Net or FNO) that maps the current
(normalised, conservative) state + static terrain channels + breach forcing to the
NEXT state. It predicts a RESIDUAL added to the current state, masked to the
floodplain, so dry/boundary cells stay exactly zero.

  in  = 3 (state h,hu,hv) + S (static: z,manning,floodplain,breach) + 2 (forcing@k,k+1)
  out = 3 (delta h,hu,hv)

Backbones
---------
  'unet' : classic U-Net (GroupNorm+SiLU), pads to a multiple of 2**depth.
  'fno'  : 2D Fourier Neural Operator - resolution-flexible (no padding needed),
           which is the enabler for the 25 m -> 5 m super-resolution path.

Both backbones zero-initialise their final layer, so the operator starts as the
identity (zero residual) for stable early training.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# U-Net backbone
# --------------------------------------------------------------------------- #
def _norm_groups(channels: int, max_groups: int = 8) -> int:
    """Largest group count <= max_groups that divides `channels` (>=1)."""
    return max(g for g in range(1, min(max_groups, channels) + 1) if channels % g == 0)


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, groups: int = 8):
        super().__init__()
        g = _norm_groups(cout, groups)
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(g, cout), nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(g, cout), nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 3, base: int = 32, depth: int = 4):
        super().__init__()
        self.depth = depth
        self.pad_mult = 2 ** depth
        chs = [base * (2 ** i) for i in range(depth + 1)]

        self.inc = ConvBlock(in_ch, chs[0])
        self.pool = nn.MaxPool2d(2)
        self.downs = nn.ModuleList(ConvBlock(chs[i], chs[i + 1]) for i in range(depth))
        self.upconvs = nn.ModuleList(
            nn.ConvTranspose2d(chs[i], chs[i - 1], 2, stride=2)
            for i in range(depth, 0, -1))
        self.ups = nn.ModuleList(ConvBlock(chs[i], chs[i - 1]) for i in range(depth, 0, -1))
        self.outc = nn.Conv2d(chs[0], out_ch, 1)
        nn.init.zeros_(self.outc.weight)
        nn.init.zeros_(self.outc.bias)

    def forward(self, x):
        H, W = x.shape[-2:]
        ph = (self.pad_mult - H % self.pad_mult) % self.pad_mult
        pw = (self.pad_mult - W % self.pad_mult) % self.pad_mult
        x = F.pad(x, (0, pw, 0, ph))

        skips = []
        h = self.inc(x)
        for down in self.downs:
            skips.append(h)
            h = down(self.pool(h))
        for upconv, up, skip in zip(self.upconvs, self.ups, reversed(skips)):
            h = upconv(h)
            h = up(torch.cat([h, skip], dim=1))
        out = self.outc(h)
        return out[..., :H, :W]


# --------------------------------------------------------------------------- #
# FNO backbone
# --------------------------------------------------------------------------- #
class SpectralConv2d(nn.Module):
    """2D spectral convolution: linear transform on the low-frequency modes."""

    def __init__(self, in_ch: int, out_ch: int, modes1: int, modes2: int):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.modes1, self.modes2 = modes1, modes2
        scale = 1.0 / (in_ch * out_ch)
        # real/imag stored as last dim of size 2 -> view_as_complex
        self.w1 = nn.Parameter(scale * torch.rand(in_ch, out_ch, modes1, modes2, 2))
        self.w2 = nn.Parameter(scale * torch.rand(in_ch, out_ch, modes1, modes2, 2))

    @staticmethod
    def _mul(x, w):  # (B,in,m1,m2) x (in,out,m1,m2) -> (B,out,m1,m2), complex
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def forward(self, x):
        x = x.float()                                   # FFT needs float32 (AMP-safe)
        B, C, H, W = x.shape
        m1 = min(self.modes1, H // 2)
        m2 = min(self.modes2, W // 2 + 1)
        x_ft = torch.fft.rfft2(x, norm="ortho")         # (B,C,H,W//2+1)
        w1 = torch.view_as_complex(self.w1)[:, :, :m1, :m2]
        w2 = torch.view_as_complex(self.w2)[:, :, :m1, :m2]
        out_ft = torch.zeros(B, self.out_ch, H, W // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :m1, :m2] = self._mul(x_ft[:, :, :m1, :m2], w1)
        out_ft[:, :, -m1:, :m2] = self._mul(x_ft[:, :, -m1:, :m2], w2)
        return torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")


class FNO2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 3, width: int = 36,
                 modes: int = 24, n_layers: int = 4):
        super().__init__()
        self.fc0 = nn.Conv2d(in_ch, width, 1)
        self.specs = nn.ModuleList(
            SpectralConv2d(width, width, modes, modes) for _ in range(n_layers))
        self.ws = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(n_layers))
        self.norms = nn.ModuleList(
            nn.GroupNorm(_norm_groups(width), width) for _ in range(n_layers))
        self.fc1 = nn.Conv2d(width, 128, 1)
        self.fc2 = nn.Conv2d(128, out_ch, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        x = self.fc0(x)
        for spec, w, norm in zip(self.specs, self.ws, self.norms):
            x = x + norm(F.silu(spec(x) + w(x)))        # residual Fourier layer
        return self.fc2(F.silu(self.fc1(x)))


# --------------------------------------------------------------------------- #
# Operator wrapper (shared physics: residual + floodplain mask + forcing inject)
# --------------------------------------------------------------------------- #
def build_backbone(name: str, in_ch: int, **kw) -> nn.Module:
    if name == "unet":
        return UNet(in_ch, 3, base=kw.get("base", 32), depth=kw.get("depth", 4))
    if name == "fno":
        return FNO2d(in_ch, 3, width=kw.get("fno_width", 36),
                     modes=kw.get("fno_modes", 24), n_layers=kw.get("fno_layers", 4))
    raise ValueError(f"unknown backbone {name!r}")


class FloodOperator(nn.Module):
    """One-step operator: (state, forcing) -> next state (residual + floodplain mask)."""

    def __init__(self, static_tensor: torch.Tensor, floodplain_mask: torch.Tensor,
                 breach_mask: torch.Tensor, backbone: str = "unet", **kw):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("static", static_tensor.float())                 # (S,nx,ny)
        self.register_buffer("fpmask", floodplain_mask.float().unsqueeze(0))  # (1,nx,ny)
        self.register_buffer("breach", breach_mask.float().unsqueeze(0))      # (1,nx,ny)
        in_ch = 3 + static_tensor.shape[0] + 2
        self.net = build_backbone(backbone, in_ch, **kw)

    def forward(self, state: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
        # state (B,3,nx,ny) ; forcing (B,2) = [f_k, f_{k+1}]
        B = state.shape[0]
        st = self.static.unsqueeze(0).expand(B, -1, -1, -1)
        f0 = forcing[:, 0].view(B, 1, 1, 1) * self.breach
        f1 = forcing[:, 1].view(B, 1, 1, 1) * self.breach
        x = torch.cat([state, st, f0, f1], dim=1)
        res = self.net(x)
        return (state + res) * self.fpmask

    @torch.no_grad()
    def rollout(self, state0: torch.Tensor, forcing_seq: torch.Tensor) -> torch.Tensor:
        """Autoregress from state0 (1,3,nx,ny) over forcing_seq (NT,).

        Returns (NT, 3, nx, ny) including the given initial state.
        """
        self.eval()
        x = state0
        out = [x]
        for k in range(forcing_seq.shape[0] - 1):
            x = self.forward(x, forcing_seq[k:k + 2].view(1, 2))
            out.append(x)
        return torch.cat(out, dim=0)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    nx, ny, S = 404, 548, 4
    static = torch.randn(S, nx, ny)
    fp = (torch.rand(nx, ny) > 0.5)
    br = torch.zeros(nx, ny, dtype=torch.bool); br[200, 300] = True
    x = torch.randn(2, 3, nx, ny); f = torch.rand(2, 2)
    for bk, kw in [("unet", dict(base=8, depth=4)),
                   ("fno", dict(fno_width=12, fno_modes=10, fno_layers=3))]:
        op = FloodOperator(static, fp, br, backbone=bk, **kw)
        y = op(x, f)
        roll = op.rollout(x[:1], torch.rand(6))
        assert y.shape == x.shape and roll.shape == (6, 3, nx, ny)
        # identity start: zero-init head -> output == input (on floodplain)
        d = ((y - x) * op.fpmask).abs().max().item()
        print(f"{bk:4s}: {count_params(op)/1e6:.2f}M params  fwd {tuple(y.shape)}  "
              f"rollout {tuple(roll.shape)}  identity_start_dev={d:.2e}")
    print("[model self-test PASSED]")
