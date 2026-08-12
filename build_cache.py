"""Build .npz caches for all scenarios (one-time, ~8 min). Idempotent."""
import time
import numpy as np

from dataset import (DATA_ROOT, list_scenarios, parse_params, parse_grid,
                     build_static, preprocess_scenario)


def main() -> None:
    names = list_scenarios()
    p = parse_params(DATA_ROOT / names[0] / "data" / "params.txt")
    grid = parse_grid(DATA_ROOT / names[0] / "grid.txt.used", p["nx"], p["ny"])
    static = build_static(grid)
    xy = np.stack([static.x, static.y], axis=-1)

    t0 = time.time()
    for i, name in enumerate(names, 1):
        sc = preprocess_scenario(DATA_ROOT / name, static_xy=xy, rebuild=False)
        print(f"[{i:2d}/{len(names)}] {name}: states {sc.states.shape} "
              f"forcing[{sc.forcing.min():.3f},{sc.forcing.max():.3f}]  "
              f"({time.time()-t0:.0f}s)", flush=True)
    print(f"DONE: {len(names)} scenarios cached in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
