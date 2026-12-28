# Edge benchmark

Device: NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super  
L4T: # R39 (release), REVISION: 2.1, GCID: 46758480, BOARD: generic, EABI: aarch64, DATE: Fri Aug  7 05:54:22 AM UTC 2026  
TensorRT: 10.16.2.10  CUDA: 13.2.86  Power mode: NV Power Mode: MAXN_SUPER

## Speed and power

| Model | Prec. | Params (M) | GMACs | GPU ms median (p99) | Latency ms median (p99) | FPS | E2E ms mean (p99) | E2E FPS | Power (W) | Idle (W) | mJ/frame | max temp (°C) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PolypOrient (c8_in) | fp16 | 0.874 | 4.85 | 1.902 (1.926) | 2.012 (2.039) | 524.9 | 18.66 (37.41) | 53.6 | 19.70 | 6.30 | 37.5 | 49.6 |
| PolypOrient (c8_in) | fp32 | 0.874 | 4.85 | 7.906 (7.932) | 8.048 (8.086) | 126.5 | 24.55 (42.82) | 40.7 | 19.27 | 6.34 | 152.3 | 51.5 |
| EDANet | fp16 | 0.679 | 2.10 | 2.559 (2.566) | 2.676 (2.690) | 390.7 | 19.46 (37.55) | 51.4 | 17.61 | 6.35 | 45.1 | 50.8 |
| EDANet | fp32 | 0.679 | 2.10 | 7.286 (7.295) | 7.381 (7.391) | 137.2 | 24.24 (43.23) | 41.3 | 17.59 | 6.36 | 128.2 | 51.3 |
| ESPNetv2 | fp16 | 0.509 | 0.57 | 2.955 (2.967) | 3.086 (3.104) | 338.2 | 20.86 (40.14) | 47.9 | 16.59 | 6.35 | 49.0 | 50.1 |
| ESPNetv2 | fp32 | 0.509 | 0.57 | 6.073 (6.088) | 6.193 (6.212) | 164.6 | 23.93 (43.20) | 41.8 | 17.53 | 6.35 | 106.5 | 50.6 |
| NanoNet-A | fp16 | 0.231 | 1.99 | 4.428 (4.445) | 4.537 (4.563) | 225.7 | 21.43 (41.00) | 46.7 | 19.95 | 6.34 | 88.4 | 52.2 |
| NanoNet-A | fp32 | 0.231 | 1.99 | 9.496 (9.513) | 9.600 (9.618) | 105.3 | 26.50 (45.68) | 37.7 | 19.41 | 6.35 | 184.4 | 52.7 |
| MK-UNet | fp16 | 0.316 | 0.62 | 4.828 (4.840) | 4.938 (4.957) | 207.0 | 22.37 (41.77) | 44.7 | 17.88 | 6.34 | 86.4 | 51.5 |
| MK-UNet | fp32 | 0.316 | 0.62 | 7.842 (7.859) | 7.930 (7.947) | 127.5 | 25.56 (44.78) | 39.1 | 18.83 | 6.37 | 147.7 | 51.8 |
| TinyU-Net | fp16 | 0.481 | 3.14 | 18.255 (18.273) | 18.364 (18.398) | 54.7 | 35.72 (54.70) | 28.0 | 18.43 | 6.34 | 336.7 | 52.2 |
| TinyU-Net | fp32 | 0.481 | 3.14 | 25.606 (25.921) | 25.697 (26.015) | 39.1 | 42.44 (62.04) | 23.6 | 20.13 | 6.35 | 514.7 | 53.0 |

## Size and memory

| Model | Prec. | Params (M) | Weights in ONNX (M) | Size: engine (MB) | ONNX (MB) | Peak GPU mem. (MiB) | Act. (MB) | Process RAM rise (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PolypOrient (c8_in) | fp16 | 0.874 | 6.986 | 14.02 | 26.70 | 24 | 11.2 | 127 |
| PolypOrient (c8_in) | fp32 | 0.874 | 6.986 | 47.53 | 26.70 | 70 | 22.2 | 222 |
| EDANet | fp16 | 0.679 | 0.677 | 1.91 | 2.61 | 9 | 8.4 | 170 |
| EDANet | fp32 | 0.679 | 0.677 | 3.06 | 2.61 | 17 | 14.6 | 84 |
| ESPNetv2 | fp16 | 0.509 | 0.510 | 2.77 | 2.02 | 12 | 10.6 | 103 |
| ESPNetv2 | fp32 | 0.509 | 0.510 | 3.41 | 2.02 | 21 | 19.2 | 196 |
| NanoNet-A | fp16 | 0.231 | 0.229 | 1.43 | 0.93 | 49 | 49.2 | 164 |
| NanoNet-A | fp32 | 0.231 | 0.229 | 1.79 | 0.93 | 88 | 84.8 | 181 |
| MK-UNet | fp16 | 0.316 | 0.310 | 2.60 | 1.27 | 20 | 19.4 | 206 |
| MK-UNet | fp32 | 0.316 | 0.310 | 3.12 | 1.27 | 33 | 32.0 | 217 |
| TinyU-Net | fp16 | 0.481 | 0.478 | 2.27 | 1.89 | 104 | 103.7 | 134 |
| TinyU-Net | fp32 | 0.481 | 0.478 | 2.79 | 1.89 | 213 | 207.7 | 189 |

## Accuracy of the engine against PyTorch

| Model | Prec. | Dice PyTorch | Dice device | Δ vs PyTorch | max |Δ| image | images |Δ|>0.01 | max logit diff | flipped px (%) | non-finite |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PolypOrient (c8_in) | fp16 | 0.8368 | 0.8368 | 0.0000 | 0.0278 | 6 | 0.1303 | 0.031 | 0 |
| PolypOrient (c8_in) | fp32 | 0.8368 | 0.8368 | 0.0000 | 0.0000 | 0 | 0.0000 | 0.000 | 0 |
| EDANet | fp16 | 0.7697 | 0.7697 | 0.0000 | 0.0117 | 2 | 0.0863 | 0.043 | 0 |
| EDANet | fp32 | 0.7697 | 0.7697 | 0.0000 | 0.0001 | 0 | 0.0000 | 0.000 | 0 |
| ESPNetv2 | fp16 | 0.6762 | 0.6761 | 0.0000 | 0.0085 | 0 | 0.0322 | 0.040 | 0 |
| ESPNetv2 | fp32 | 0.6762 | 0.6762 | 0.0000 | 0.0000 | 0 | 0.0000 | 0.000 | 0 |
| NanoNet-A | fp16 | 0.5664 | 0.5663 | -0.0001 | 0.0068 | 0 | 0.1662 | 0.140 | 0 |
| NanoNet-A | fp32 | 0.5664 | 0.5664 | 0.0000 | 0.0001 | 0 | 0.0001 | 0.000 | 0 |
| MK-UNet | fp16 | 0.7399 | 0.7398 | -0.0001 | 0.0161 | 4 | 0.1442 | 0.384 | 0 |
| MK-UNet | fp32 | 0.7399 | 0.7399 | 0.0000 | 0.0001 | 0 | 0.0000 | 0.000 | 0 |
| TinyU-Net | fp16 | 0.7171 | 0.7171 | 0.0000 | 0.0576 | 15 | 0.1242 | 0.111 | 0 |
| TinyU-Net | fp32 | 0.7171 | 0.7171 | 0.0000 | 0.0001 | 0 | 0.0000 | 0.000 | 0 |

## Video demo (demo_video.py)

Pipeline FPS: decoded frame → resize + normalise → engine → mask at the frame size → overlay; writing the output video (software H.264) runs in another process and is not counted.

| Model | Prec. | Source | Frames | Size | Pipeline FPS | Pipeline ms mean (p99) | Engine ms median | Power (W) | Output |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| EDANet | fp16 | CVC-ColonDB | 380 | 574×500 | 51.6 | 19.36 (28.54) | 4.10 | 8.17 | edanet_orig_fp16_CVC-ColonDB.mp4 |
| ESPNetv2 | fp16 | CVC-ColonDB | 380 | 574×500 | 48.9 | 20.44 (26.36) | 5.26 | 8.26 | espnetv2_orig_fp16_CVC-ColonDB.mp4 |
| MK-UNet | fp16 | CVC-ColonDB | 380 | 574×500 | 42.8 | 23.36 (30.42) | 6.79 | 8.73 | mkunet_fp16_CVC-ColonDB.mp4 |
| NanoNet-A | fp16 | CVC-ColonDB | 380 | 574×500 | 48.3 | 20.72 (25.71) | 5.88 | 9.02 | nanonet_orig_fp16_CVC-ColonDB.mp4 |
| PolypOrient (c8_in) | fp16 | CVC-ColonDB | 380 | 574×500 | 55.9 | 17.90 (23.52) | 3.23 | 8.17 | polyporient_fp16_CVC-ColonDB.mp4 |
| TinyU-Net | fp16 | CVC-ColonDB | 380 | 574×500 | 29.2 | 34.30 (37.82) | 20.12 | 11.43 | tinyunet_fp16_CVC-ColonDB.mp4 |

## Peak GPU memory and per-layer profile (profile_layers.py)

Peak GPU mem.: device memory TensorRT allocates for the engine (weights + activation scratch), from the `[MemUsageChange] ... now: GPU` line after the execution context is created. Profiled total: sum of the per-layer times with the profiler attached (it synchronises after every layer, so it is above the plain compute time measured without it).

| Model | Prec. | Peak GPU mem. (MiB) | Engine layers | Plain compute ms (median) | Profiled total ms | Largest stages |
|---|---|---:|---:|---:|---:|---|
| PolypOrient (c8_in) | fp16 | 24 | 62 | 2.144 | 2.193 | (forward ops) 22.4%, input_norm 12.0%, encoder.2 11.5% |
| PolypOrient (c8_in) | fp32 | 70 | 67 | 8.077 | 8.114 | encoder.2 19.0%, encoder.1 14.6%, (forward ops) 13.5% |
| EDANet | fp16 | 9 | 103 | 2.955 | 3.052 | eda1 37.6%, eda2 27.2%, (input/output copies) 16.4% |
| EDANet | fp32 | 17 | 99 | 7.690 | 7.762 | eda1 43.3%, eda2 26.4%, down3 16.9% |
| ESPNetv2 | fp16 | 12 | 551 | 4.231 | 5.765 | net/level2_0 16.0%, pspMod 11.0%, net/level3_0 9.2% |
| ESPNetv2 | fp32 | 21 | 540 | 7.374 | 9.926 | pspMod 16.7%, net/level2_0 11.4%, net/level3.1 6.5% |
| NanoNet-A | fp16 | 49 | 101 | 4.741 | 4.802 | blocks.2 29.9%, blocks.1 15.9%, (input/output copies) 12.8% |
| NanoNet-A | fp32 | 88 | 57 | 9.679 | 9.719 | blocks.2 24.6%, (forward ops) 24.3%, blocks.1 12.8% |
| MK-UNet | fp16 | 20 | 227 | 5.692 | 7.100 | encoder1 14.5%, encoder2 10.7%, decoder5 10.5% |
| MK-UNet | fp32 | 33 | 224 | 8.781 | 10.561 | encoder1 13.7%, encoder2 12.2%, decoder5 10.8% |
| TinyU-Net | fp16 | 104 | 208 | 18.894 | 19.203 | decoder1 40.3%, decoder2 20.3%, encoder1 11.2% |
| TinyU-Net | fp32 | 213 | 203 | 26.236 | 26.235 | decoder1 35.9%, decoder2 17.6%, encoder1 12.6% |

### PolypOrient (c8_in) fp16: time per stage

| Stage | ms | % |
|---|---:|---:|
| input_norm | 0.2637 | 12.0 |
| (forward ops) | 0.4919 | 22.4 |
| stem.0 | 0.0990 | 4.5 |
| stem.1 | 0.0687 | 3.1 |
| encoder.0 | 0.1744 | 8.0 |
| encoder.1 | 0.2193 | 10.0 |
| encoder.2 | 0.2524 | 11.5 |
| encoder.3 | 0.1816 | 8.3 |
| project.2 | 0.0130 | 0.6 |
| decoder.2 | 0.0846 | 3.9 |
| project.1 | 0.0143 | 0.7 |
| decoder.1 | 0.1121 | 5.1 |
| project.0 | 0.0170 | 0.8 |
| decoder.0 | 0.1496 | 6.8 |
| heads.0 | 0.0516 | 2.4 |

### EDANet fp16: time per stage

| Stage | ms | % |
|---|---:|---:|
| (input/output copies) | 0.5007 | 16.4 |
| down1 | 0.1781 | 5.8 |
| down2 | 0.1315 | 4.3 |
| eda1 | 1.1484 | 37.6 |
| down3 | 0.2115 | 6.9 |
| eda2 | 0.8315 | 27.2 |
| project | 0.0251 | 0.8 |
| (forward ops) | 0.0252 | 0.8 |

### ESPNetv2 fp16: time per stage

| Stage | ms | % |
|---|---:|---:|
| (input/output copies) | 0.2351 | 4.1 |
| net/level1 | 0.1620 | 2.8 |
| net/level2_0 | 0.9226 | 16.0 |
| net/level3_0 | 0.5304 | 9.2 |
| net/level3.0 | 0.3082 | 5.3 |
| net/level3.1 | 0.3022 | 5.2 |
| net/level3.2 | 0.2946 | 5.1 |
| net/level4_0 | 0.2726 | 4.7 |
| net/level4.0 | 0.2322 | 4.0 |
| net/level4.1 | 0.2509 | 4.4 |
| net/level4.2 | 0.2498 | 4.3 |
| net/level4.3 | 0.2490 | 4.3 |
| net/level4.4 | 0.2486 | 4.3 |
| net/level4.5 | 0.2490 | 4.3 |
| net/level4.6 | 0.2458 | 4.3 |
| proj_L4_C | 0.0341 | 0.6 |
| (forward ops) | 0.1755 | 3.0 |
| pspMod | 0.6335 | 11.0 |
| project_l3 | 0.0168 | 0.3 |
| act_l3 | 0.0031 | 0.1 |
| project_l2 | 0.0542 | 0.9 |
| project_l1 | 0.0954 | 1.7 |

### NanoNet-A fp16: time per stage

| Stage | ms | % |
|---|---:|---:|
| (input/output copies) | 0.6152 | 12.8 |
| encoder | 0.5339 | 11.1 |
| skips.1 | 0.0880 | 1.8 |
| skips.0 | 0.0514 | 1.1 |
| bottom | 0.2134 | 4.4 |
| skips.2 | 0.1311 | 2.7 |
| (forward ops) | 0.4148 | 8.6 |
| blocks.0 | 0.4068 | 8.5 |
| blocks.1 | 0.7648 | 15.9 |
| blocks.2 | 1.4358 | 29.9 |
| head | 0.1473 | 3.1 |

### MK-UNet fp16: time per stage

| Stage | ms | % |
|---|---:|---:|
| encoder1 | 1.0261 | 14.5 |
| (input/output copies) | 0.4897 | 6.9 |
| (forward ops) | 0.6611 | 9.3 |
| encoder2 | 0.7606 | 10.7 |
| encoder3 | 0.4004 | 5.6 |
| encoder4 | 0.2483 | 3.5 |
| encoder5 | 0.1198 | 1.7 |
| CA1 | 0.0734 | 1.0 |
| SA | 0.1753 | 2.5 |
| decoder1 | 0.0909 | 1.3 |
| AG1 | 0.0884 | 1.2 |
| CA2 | 0.0642 | 0.9 |
| SA_1 | 0.0111 | 0.2 |
| decoder2 | 0.1156 | 1.6 |
| AG2 | 0.1327 | 1.9 |
| CA3 | 0.0771 | 1.1 |
| SA_2 | 0.0118 | 0.2 |
| decoder3 | 0.2385 | 3.4 |
| AG3 | 0.2344 | 3.3 |
| CA4 | 0.1031 | 1.5 |
| SA_3 | 0.0159 | 0.2 |
| decoder4 | 0.4021 | 5.7 |
| AG4 | 0.4929 | 6.9 |
| CA5 | 0.1441 | 2.0 |
| SA_4 | 0.0376 | 0.5 |
| decoder5 | 0.7439 | 10.5 |
| out4 | 0.1407 | 2.0 |

### TinyU-Net fp16: time per stage

| Stage | ms | % |
|---|---:|---:|
| encoder1 | 2.1487 | 11.2 |
| (input/output copies) | 0.5260 | 2.7 |
| encoder2 | 1.0923 | 5.7 |
| encoder3 | 0.5688 | 3.0 |
| encoder4 | 0.3559 | 1.9 |
| decoder4 | 0.7121 | 3.7 |
| decoder3 | 1.9362 | 10.1 |
| decoder2 | 3.8900 | 20.3 |
| decoder1 | 7.7356 | 40.3 |
| final_conv | 0.2369 | 1.2 |

Checks (mDice change from PyTorch above 0.002, non-finite outputs, missing reference):
- none

## Column definitions

- **Params (M)**: learned parameters of the trained PyTorch model (millions), counted by code.
- **Weights in ONNX (M)**: values stored in the exported ONNX file, i.e. what the engine has to hold. Equal to the parameters for the baselines (minus the folded BatchNorm statistics); larger for PolypOrient, whose oriented kernels and shared BatchNorm are folded into plain convolutions before export (re-parameterisation).
- **Size (MB)**: on-disk size of the serialized TensorRT engine file (`engines/<model>_<precision>.engine`), in MB (2^20 bytes). It holds the weights in that precision plus the kernels TensorRT selected for this device. It is not the parameter count, not the PyTorch checkpoint and not memory at run time.
- **ONNX (MB)**: size of the FP32 ONNX file the engine was built from.
- **Peak GPU mem. (MiB)**: device memory TensorRT allocates for the engine, weights + activation scratch, as TensorRT reports it once the execution context exists (`[MemUsageChange] ... IExecutionContext creation: ... now: GPU b (MiB)` in the `trtexec` log); batch 1, 352x352. The 2 MB of input/output buffers come on top.
- **Process RAM rise (MB)**: highest used RAM (tegrastats, 100 ms sampling) during the whole `trtexec` run minus the idle level. CPU and GPU share the Jetson's RAM, so this is the footprint of a whole inference process; it is dominated by CUDA and TensorRT loading their libraries and kernels, varies by tens of MB from run to run, and is not a property of the model: for information only.
- **Act. (MB)**: activation (scratch) memory the engine requests, from TensorRT (`device_memory_size`).
- **GPU (ms)**: engine compute time per frame from `trtexec` (CUDA graph), median (99th percentile).
- **Latency (ms)**: `trtexec` latency per frame = copy in + compute + copy out, median (99th percentile).
- **FPS**: `trtexec` throughput, batch 1.
- **E2E (ms) / E2E FPS**: one frame through the whole pipeline on the device: resize + normalise (NumPy), copy in, engine, copy out, resize to the image size + sigmoid + min-max; mean over the 798 test images. File decoding not included (a camera frame is already decoded).
- **Power (W)**: mean of the module input rail VDD_IN (whole module) during the steady part of `trtexec`; **Idle (W)**: same rail at rest just before. **Energy (mJ/frame)** = Power / FPS.
- **Dice PyTorch**: the trained model in PyTorch FP32 on the PC, same weights, same pipeline (`reference/<model>_torch.csv`). **Δ vs PyTorch**: mDice on the device minus mDice of PyTorch (macro mean of the five sets); **max |Δ| image**: largest per-image Dice change; **max logit diff**: largest absolute difference of the raw logits on the images saved in `reference/<model>_torch_logits.npz`; **flipped px (%)**: largest share of pixels whose binary mask differs from PyTorch on those images.
