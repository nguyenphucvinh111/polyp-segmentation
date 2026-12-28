#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
mkdir -p results
PY="$(python3 -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')"

have() { python3 -c "import $1" 2>/dev/null; }
for MODULE in numpy PIL; do
    if have "$MODULE"; then echo "[ok] python3 has $MODULE"; continue; fi
    PACKAGE=$([ "$MODULE" = PIL ] && echo pillow || echo numpy)
    WHEEL="$(ls wheels/${PACKAGE}-*-cp${PY}-*aarch64*.whl 2>/dev/null | head -1)"
    if command -v pip3 >/dev/null && [ -n "$WHEEL" ]; then
        pip3 install --user --no-index "$WHEEL" || pip3 install --user --no-index --break-system-packages "$WHEEL"
    elif [ -n "$WHEEL" ]; then                      # no pip: a wheel is a zip of site-packages
        mkdir -p pylib && python3 -m zipfile -e "$WHEEL" pylib/
    else
        echo "no offline wheel for $PACKAGE and python $PY: trying apt (needs internet)"
        sudo apt-get install -y "python3-$( [ "$PACKAGE" = pillow ] && echo pil || echo numpy )"
    fi
    if have "$MODULE" || PYTHONPATH=pylib python3 -c "import $MODULE" 2>/dev/null; then echo "[ok] $MODULE installed"
    else echo "[FAILED] $MODULE: send results/environment.txt"; fi
done

echo; echo "== power mode now"; nvpmodel -q 2>&1 | head -3
echo "== locking clocks at the maximum of this mode (sudo)"
sudo jetson_clocks && sudo jetson_clocks --fan 2>/dev/null
sudo jetson_clocks --show 2>/dev/null | grep -E "GPU|EMC|CPU Cluster|FAN|NV Power Mode" | head -8 | tee results/clocks.txt
echo; echo "Done. jetson_clocks lasts until the next reboot: run this script again after rebooting."
