# Edge evaluation on the Jetson Orin Nano

These scripts produce the Jetson measurements of the paper (TensorRT, batch 1, 352 x 352 input,
FP16 with FP32 as a reference). The work is split in two parts:

| Folder | Runs on | Content |
|---|---|---|
| `pc_tools/` | the PC, with PyTorch | ONNX export with checks, PyTorch reference outputs, unit tests of the device scripts |
| `polyp_edge/` | the Jetson, without PyTorch | engine build, speed / power / memory, accuracy against PyTorch, per-layer profile, video demo, tables |

On the Jetson only TensorRT (part of JetPack), Python 3, NumPy and Pillow are needed.

## Models

`polyp_edge/models.txt` lists the measured models: PolypOrient and every baseline below one
million parameters (EDANet, ESPNetv2, NanoNet-A, MK-UNet and TinyU-Net), except:

* ENet, whose max-unpooling layers the TensorRT toolchain could not build;
* DHR-Net, MALUNet and EGE-UNet, the three least accurate networks (macro Dice below 0.47);
* EDANet + ACI (`edanet_eq`), the control of the ablation, which has the same layers as EDANet.

PraNet, U-Net, CMUNeXt and Fast-SCNN have more than one million parameters. CMUNeXt and
Fast-SCNN can still be measured: export them with `--models cmunext fast_scnn` and add them to
`models.txt`.

PolypOrient is folded before export (`fold_polyporient` in `pc_tools/export_onnx.py`). After
training, the ring of eight orientations and the BatchNorm shared by the orientations are
constants, so every RR-Conv layer becomes an ordinary convolution with bias, in the manner of
RepVGG. The input standardization is computed as a mean of 16 x 16 block means, so that no sum
overflows in FP16. The folded network computes the same function; the export compares it with
the original network.

## 1. On the PC

Weights: the `.pth` files of the release (see the main README). Test data: the five test sets
of `TestDataset/`. The package folder is `polyp_edge/`. The PC tools also need ONNX and ONNX Runtime
(`pip install onnx onnxruntime`).

```bash
python deploy/jetson/pc_tools/export_onnx.py --repo . --weights weights \
    --data data/TestDataset --table paper/data/baseline_metrics_seed42.csv \
    --package deploy/jetson/polyp_edge
python deploy/jetson/pc_tools/torch_reference.py --repo . --weights weights \
    --data data/TestDataset --package deploy/jetson/polyp_edge
python -m unittest deploy/jetson/pc_tools/test_jetson_scripts.py
```

For each model, `export_onnx.py` loads the checkpoint strictly, exports ONNX (opset 16, static
input 1 x 3 x 352 x 352), compares onnxruntime with PyTorch, scores the 798 test images with the
NumPy pipeline of the Jetson (`polyp_edge/edge_eval.py`) and compares the result with the scores
of the training run. The results go to `polyp_edge/manifest.json` and `polyp_edge/onnx/`.
`torch_reference.py` writes, for every model, the per-image Dice of the PyTorch model and the
raw logits of ten images to `polyp_edge/reference/`; the Jetson compares its engines with them.

Copy `polyp_edge/` to the Jetson, with the five test sets in `polyp_edge/TestDataset/`.

## 2. On the Jetson

```bash
bash check_env.sh                 # step 1: device, JetPack/L4T, TensorRT, CUDA, power modes
sudo nvpmodel -m <id>             # step 2: the most powerful power mode, e.g. MAXN_SUPER
bash setup_jetson.sh              #         NumPy and Pillow, jetson_clocks, fan at maximum
bash build_engines.sh             # step 3: one FP16 and one FP32 engine per model
nohup bash run_all.sh > results/run_all.log 2>&1 &   # steps 4 to 7
```

`run_all.sh` runs, in this order:

* `benchmark.py --skip_accuracy` (step 4): GPU compute time, latency and throughput with
  `trtexec` (3 s warm-up, 30 s timing, CUDA graph), with power, temperature, GPU clock and
  memory sampled by `tegrastats`;
* `profile_layers.py` (step 7): per-layer profile, summed by PyTorch module through the ONNX
  node names, and the device memory TensorRT allocates for each engine;
* `benchmark.py --skip_latency`: per-image accuracy of every engine on the 798 test images,
  against the PyTorch reference of `reference/`;
* `demo_video.py --precision fp16` for every model (step 6): the 380 frames of CVC-ColonDB as
  a video, end-to-end frame rate and an MP4 with the predicted region;
* `report.py` (step 5): `results/edge_summary.md` and the LaTeX tables.

`jetson_clocks` does not survive a reboot: run `setup_jetson.sh` again after each one. All
models must be measured in the same power mode. Engines are tied to the device and the TensorRT
version that built them; rebuild them with `FORCE=1 bash build_engines.sh`.

## Measurements

| Quantity | Definition |
|---|---|
| GPU compute (ms) | `computeMs` of every inference in the `trtexec` timing run, batch 1 |
| Latency (ms) | host-to-device copy + engine + device-to-host copy, from `trtexec` |
| Throughput (FPS) | `trtexec` throughput over the 30 s run |
| End-to-end FPS | resize and normalization, copies, engine, resize to the image size, sigmoid and min-max, over the 798 test images |
| Engine size (MB) | size of the serialized FP16 or FP32 engine on disk |
| Peak GPU memory (MiB) | device memory TensorRT allocates for the engine (weights and activations), from the `trtexec` log |
| Power (W) | mean of the `VDD_IN` rail (whole module) under full GPU load; idle power is also recorded |
| Energy per frame (mJ) | power divided by throughput |

For PolypOrient the engine stores the unfolded kernels of the eight orientations, so its size is
larger than its 873,844 trained parameters suggest.

The measurements of the paper were made on an NVIDIA Jetson Orin Nano Super developer kit with
L4T R39.2.1, TensorRT 10.16.2.10 and CUDA 13.2.86, in the MAXN_SUPER power mode with
`jetson_clocks` and the fan at full speed.
