"""Offline unit tests for model.py — small grids, CPU only, no data."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import FNO2d, FloodOperator, UNet


def _make_operator(backbone: str, nx: int = 24, ny: int = 20):
    g = torch.Generator().manual_seed(0)
    static = torch.randn(4, nx, ny, generator=g)
    fp = (torch.rand(nx, ny, generator=g) > 0.3).float()
    breach = torch.zeros(nx, ny)
    breach[nx // 2, ny // 2] = 1.0
    kw = {"base": 8, "depth": 2} if backbone == "unet" else \
         {"fno_width": 8, "fno_modes": 4, "fno_layers": 2}
    return FloodOperator(static, fp, breach, backbone=backbone, **kw), fp


def test_unet_shape_pads_non_power_of_two():
    net = UNet(in_ch=9, out_ch=3, base=8, depth=2)
    x = torch.randn(2, 9, 25, 21)          # not a multiple of 2^depth
    y = net(x)
    assert y.shape == (2, 3, 25, 21)


def test_fno_resolution_flexible():
    net = FNO2d(in_ch=9, out_ch=3, width=8, modes=4, n_layers=2)
    y1 = net(torch.randn(1, 9, 16, 16))
    y2 = net(torch.randn(1, 9, 32, 32))    # same weights, different resolution
    assert y1.shape[-2:] == (16, 16)
    assert y2.shape[-2:] == (32, 32)


def test_operator_identity_at_init():
    """Final layer is zero-initialised -> the operator starts as the identity
    (masked to the floodplain)."""
    op, fp = _make_operator("unet")
    state = torch.randn(1, 3, 24, 20) * fp
    out = op(state, torch.zeros(1, 2))
    assert torch.allclose(out, state * fp, atol=1e-5)


def test_operator_masks_dry_cells_exactly_zero():
    op, fp = _make_operator("unet")
    state = torch.randn(1, 3, 24, 20)
    out = op(state, torch.ones(1, 2))
    dry = (fp == 0)
    assert torch.all(out[:, :, dry] == 0.0)


def test_rollout_length_and_start():
    op, fp = _make_operator("unet")
    state0 = (torch.randn(1, 3, 24, 20) * fp)
    forcing = torch.linspace(0, 1, 6)
    traj = op.rollout(state0, forcing)
    assert traj.shape == (6, 3, 24, 20)
    assert torch.allclose(traj[0], state0[0])
