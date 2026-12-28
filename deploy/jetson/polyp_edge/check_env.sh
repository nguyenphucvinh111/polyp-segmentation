#!/usr/bin/env bash
cd "$(dirname "$0")"
mkdir -p results
{
echo "== device";        tr -d '\0' < /proc/device-tree/model 2>/dev/null; echo
echo "== L4T";           cat /etc/nv_tegra_release 2>/dev/null
echo "== JetPack";       dpkg-query -W -f='${Package} ${Version}\n' nvidia-jetpack 2>/dev/null || echo "nvidia-jetpack package not installed"
echo "== OS";            grep PRETTY_NAME /etc/os-release; uname -r
echo "== TensorRT";      python3 -c 'import tensorrt; print("python tensorrt", tensorrt.__version__)' 2>&1 | tail -1
                         dpkg-query -W -f='${Package} ${Version}\n' 'libnvinfer*' 'tensorrt*' 2>/dev/null | head -8
echo "== trtexec";       command -v trtexec || ls /usr/src/tensorrt/bin/trtexec 2>/dev/null || echo "trtexec NOT FOUND"
echo "== CUDA";          cat /usr/local/cuda/version.json 2>/dev/null | grep -A1 '"cuda"' | tail -1; ls -d /usr/local/cuda-* 2>/dev/null
echo "== cuDNN";         dpkg-query -W -f='${Package} ${Version}\n' 'libcudnn*' 2>/dev/null | head -3
echo "== python";        python3 --version
                         python3 -c 'import numpy; print("numpy", numpy.__version__)' 2>&1 | tail -1
                         python3 -c 'import PIL; print("Pillow", PIL.__version__)' 2>&1 | tail -1
                         command -v pip3 >/dev/null && echo "pip3 present" || echo "pip3 NOT present"
echo "== power mode";    nvpmodel -q 2>&1 | head -3
                         grep -o 'POWER_MODEL ID=[0-9]* NAME=[^ >]*' /etc/nvpmodel.conf 2>/dev/null
echo "== tegrastats";    command -v tegrastats || echo "tegrastats NOT FOUND"
                         timeout 3 tegrastats --interval 1000 2>/dev/null | head -1
echo "== memory / disk"; free -m | head -2; df -h "$HOME" | tail -1
echo "== package";       ls onnx/*.onnx 2>/dev/null | wc -l | sed 's/$/ ONNX files/'
                         for d in CVC-300 CVC-ClinicDB CVC-ColonDB ETIS-LaribPolypDB Kvasir; do
                             echo "$d $(ls TestDataset/$d/images 2>/dev/null | wc -l) images $(ls TestDataset/$d/masks 2>/dev/null | wc -l) masks"; done
} 2>&1 | tee results/environment.txt
echo; echo "Saved to results/environment.txt: send this file back."
