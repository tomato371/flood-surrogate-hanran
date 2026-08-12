#!/usr/bin/env bash
# Rig: wait for the Phase 2 GPU chain (run_phase2.sh: FNO -> U-Net -> evals) to
# finish, then run the full super-res training (FNO + U-Net) on the freed GPU.
#
# Launched in the background; polls every 60 s. Phase 2 is detected by counting
# python processes whose command line contains "phase2" (training AND the final
# evals match). Two consecutive zero-counts (~120 s) = done -- this skips the
# brief FNO->U-Net process-restart gap. Robust to Phase 2 success OR failure
# (either way those processes disappear and the GPU frees up).
cd "$(dirname "$0")"
EP=${1:-30}

count_phase2() {
  powershell -NoProfile -Command \
    "@(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { \$_.CommandLine -like '*phase2*' }).Count" \
    2>/dev/null | tr -d '\r\n '
}

echo "[waiter] $(date) waiting for Phase 2 to finish..."
gone=0
while true; do
  n=$(count_phase2); n=${n:-0}
  if [ "$n" = "0" ]; then
    gone=$((gone + 1))
    [ "$gone" -ge 2 ] && { echo "[waiter] Phase 2 finished (GPU free)"; break; }
  else
    gone=0
  fi
  sleep 60
done

echo "[waiter] $(date) starting super-res full training (EP=$EP)"
set -e
echo "=== super-res FNO (125m->25m proxy) ==="
python superres.py --backbone fno --fno-width 32 --fno-modes 24 --fno-layers 4 \
    --epochs "$EP" --out runs/superres_fno
echo "=== super-res U-Net (125m->25m proxy) ==="
python superres.py --backbone unet --base 32 --epochs "$EP" --out runs/superres_unet
echo "=== super-res training complete at $(date) ==="
echo "results: runs/superres_fno/{best.pt,example.png}  runs/superres_unet/{best.pt,example.png}"
