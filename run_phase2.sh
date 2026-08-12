#!/usr/bin/env bash
# Phase 2 stabilised training (pushforward) for both backbones, then evaluate.
# FNO first (the explicitly-requested backbone + super-res path), then U-Net.
# Usage: bash run_phase2.sh [EPOCHS]   (default 25)
set -e
cd "$(dirname "$0")"
EP=${1:-25}

echo "=== [1/2] FNO (pushforward, window=2) ==="
python train.py --backbone fno --fno-width 32 --fno-modes 24 --fno-layers 4 \
    --window 2 --pushforward --noise 0.01 --epochs "$EP" --val-every 2 \
    --out runs/phase2_fno

echo "=== [2/2] U-Net (pushforward, window=2) ==="
python train.py --backbone unet --base 32 --depth 4 \
    --window 2 --pushforward --noise 0.01 --epochs "$EP" --val-every 2 \
    --out runs/phase2_unet

echo "=== evaluate both on the test split ==="
python evaluate.py --ckpt runs/phase2_fno/best.pt  --out runs/phase2_fno/eval
python evaluate.py --ckpt runs/phase2_unet/best.pt --out runs/phase2_unet/eval
echo "=== Phase 2 complete ==="
