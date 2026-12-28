#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
mkdir -p results
stamp() { echo "== $(date '+%H:%M:%S') $*"; }
MODELS="$(grep -v '^\s*#' models.txt | sed 's/#.*//' | xargs)"

stamp "speed, power, memory: $MODELS"
python3 benchmark.py --skip_accuracy

stamp "per-layer profile and peak GPU memory"
python3 profile_layers.py

for m in $MODELS; do
    while [ ! -f "reference/${m}_torch.csv" ] || [ ! -f "reference/${m}_torch_logits.npz" ]; do
        stamp "waiting for reference/${m}_torch.csv and _torch_logits.npz (pc_tools/torch_reference.py)"
        sleep 60
    done
done
stamp "accuracy against PyTorch"
python3 benchmark.py --skip_latency

for m in $MODELS; do
    stamp "video demo $m fp16"
    python3 demo_video.py --model "$m" --precision fp16
done

stamp "tables"
python3 report.py > results/report_stdout.txt
stamp "done"
