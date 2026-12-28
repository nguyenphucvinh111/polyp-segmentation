#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
mkdir -p engines results/logs

TRTEXEC="$(command -v trtexec || true)"
[ -z "$TRTEXEC" ] && [ -x /usr/src/tensorrt/bin/trtexec ] && TRTEXEC=/usr/src/tensorrt/bin/trtexec
if [ -z "$TRTEXEC" ]; then
    echo "trtexec not found. Run: sudo apt install tensorrt  (or see deploy/jetson/README.md, step 1)"; exit 1
fi

VERSION="$(python3 -c 'import tensorrt; print(tensorrt.__version__)' 2>/dev/null)"
if [ -z "$VERSION" ]; then
    V="$("$TRTEXEC" --help 2>&1 | grep -o 'TensorRT v[0-9]*' | head -1 | tr -dc '0-9')"     # e.g. 100300
    [ -n "$V" ] && VERSION="$((V / 10000)).$(((V / 100) % 100)).$((V % 100))"
fi
MAJOR="${VERSION%%.*}"; REST="${VERSION#*.}"; MINOR="${REST%%.*}"
if [ -z "$MAJOR" ] || [ -z "$MINOR" ]; then echo "could not read the TensorRT version"; exit 1; fi
NEW=$(( MAJOR > 8 || (MAJOR == 8 && MINOR >= 6) ))                  # TensorRT >= 8.6
OPT_LEVEL="${OPT_LEVEL:-5}"                                         # 0..5; 3 is TensorRT's default
COMMON=(--timingCacheFile=engines/timing.cache --profilingVerbosity=detailed)
if [ "$NEW" = 1 ]; then
    COMMON+=(--memPoolSize=workspace:2048 --builderOptimizationLevel="$OPT_LEVEL" --skipInference)
else
    COMMON+=(--workspace=2048 --buildOnly)
fi
echo "trtexec: $TRTEXEC   TensorRT $VERSION   flags: ${COMMON[*]}"

if [ $# -gt 0 ]; then MODELS=("$@"); else mapfile -t MODELS < <(sed 's/#.*//; s/[[:space:]]//g; /^$/d' models.txt); fi

for MODEL in "${MODELS[@]}"; do
    ONNX="onnx/${MODEL}.onnx"
    if [ ! -f "$ONNX" ]; then echo "[skip] $ONNX not found"; continue; fi
    for PRECISION in fp16 fp32; do
        TAG="${MODEL}_${PRECISION}"
        ENGINE="engines/${TAG}.engine"
        if [ -f "$ENGINE" ] && [ "${FORCE:-0}" != 1 ]; then echo "[keep] $ENGINE"; continue; fi
        if [ "$PRECISION" = fp16 ]; then FLAGS=(--fp16); else FLAGS=(--noTF32); fi
        echo "[build] $TAG ..."
        START=$(date +%s)
        "$TRTEXEC" --onnx="$ONNX" --saveEngine="$ENGINE" "${FLAGS[@]}" "${COMMON[@]}" \
            --exportLayerInfo="results/logs/${TAG}_layers.json" > "results/logs/${TAG}_build.log" 2>&1
        CODE=$?
        SECONDS_TAKEN=$(( $(date +%s) - START ))
        if [ $CODE -eq 0 ] && [ -f "$ENGINE" ]; then
            echo "        ok in ${SECONDS_TAKEN} s, $(du -h "$ENGINE" | cut -f1)"
        else
            echo "        FAILED (code $CODE): see results/logs/${TAG}_build.log"
            grep -E "ERROR|Error|error" "results/logs/${TAG}_build.log" | head -5
            rm -f "$ENGINE"
        fi
        echo "$TAG,$CODE,$SECONDS_TAKEN,$VERSION,$OPT_LEVEL" >> results/build_times.csv
    done
done
