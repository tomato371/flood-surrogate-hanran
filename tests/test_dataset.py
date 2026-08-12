"""Offline unit tests for dataset.py — no simulator data required."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset import (NormStats, denorm_h, forcing_series, normalize_cons,
                     parse_tidal, scenario_split, to_conservative)


def test_to_conservative_math():
    # h=2, u=3, v=-1 -> [2, 6, -2]
    huv = np.zeros((3, 4, 5), np.float64)
    huv[0] = 2.0
    huv[1] = 3.0
    huv[2] = -1.0
    cons = to_conservative(huv)
    assert cons.dtype == np.float32
    assert np.allclose(cons[0], 2.0)
    assert np.allclose(cons[1], 6.0)
    assert np.allclose(cons[2], -2.0)


def test_to_conservative_dry_cells_stay_bounded():
    # u huge where h ~ 0 (wet/dry front): momentum h*u stays ~0, not 60 m/s
    huv = np.zeros((3, 2, 2), np.float64)
    huv[0] = 1e-6
    huv[1] = 60.0
    cons = to_conservative(huv)
    assert np.all(np.abs(cons[1]) < 1e-4)


def test_normalize_denorm_roundtrip():
    stats = NormStats(h_mean=0.5, h_std=0.2, hu_std=0.1, hv_std=0.1,
                      z_mean=10.0, z_std=5.0)
    fp = np.ones((4, 4), np.float32)
    cons = np.random.default_rng(0).normal(0.5, 0.1, (3, 4, 4))
    normed = normalize_cons(cons, stats, fp)
    h_back = denorm_h(normed[0], stats)
    assert np.allclose(h_back, cons[0], atol=1e-5)


def test_normalize_zeroes_non_floodplain():
    stats = NormStats(h_mean=0.0, h_std=1.0, hu_std=1.0, hv_std=1.0,
                      z_mean=0.0, z_std=1.0)
    fp = np.zeros((4, 4), np.float32)
    fp[1, 1] = 1.0
    cons = np.ones((3, 4, 4), np.float64)
    normed = normalize_cons(cons, stats, fp)
    assert normed[0, 0, 0] == 0.0
    assert normed[0, 1, 1] != 0.0


def test_normalize_clips():
    stats = NormStats(h_mean=0.0, h_std=1.0, hu_std=1.0, hv_std=1.0,
                      z_mean=0.0, z_std=1.0)
    fp = np.ones((2, 2), np.float32)
    cons = np.full((3, 2, 2), 1e6)
    normed = normalize_cons(cons, stats, fp, clip=10.0)
    assert np.all(normed <= 10.0)


def test_parse_tidal_and_forcing_series(tmp_path):
    # 1 zone, 3 time points at 0/10/20 min, values 0.0/1.0/2.0
    p = tmp_path / "tidal.txt"
    p.write_text("1 3\n1\n0 0.0\n10 1.0\n20 2.0\n")
    times, vals = parse_tidal(p)
    assert times.tolist() == [0.0, 600.0, 1200.0]     # minutes -> seconds
    assert vals.shape == (1, 3)
    # snapshots every 300 s -> t = 300, 600, 900: linear interp 0.5, 1.0, 1.5
    f = forcing_series(times, vals[0], {"NT": 3, "snap_dt": 300.0})
    assert np.allclose(f, [0.5, 1.0, 1.5])


def test_scenario_split_disjoint_and_deterministic():
    names = [f"test{i}" for i in range(1, 51)]
    s1 = scenario_split(names, seed=0)
    s2 = scenario_split(names, seed=0)
    assert s1 == s2                                    # deterministic
    all_names = s1["train"] + s1["val"] + s1["test"]
    assert sorted(all_names) == sorted(names)          # complete
    assert len(set(all_names)) == len(names)           # disjoint
    assert len(s1["test"]) >= 1 and len(s1["val"]) >= 1
