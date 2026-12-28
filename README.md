# PolypOrient: Lightweight polyp segmentation with orientation-shared convolutions

Official PyTorch implementation of PolypOrient (manuscript submitted to *Displays*).

PolypOrient is a lightweight encoder-decoder for polyp segmentation in colonoscopy frames. Each
learned 3 x 3 convolution kernel is reused in eight orientations (RR-Conv), the network is
trained from random initialization, and it has 0.874 M parameters and 4.85 G multiply-accumulate
operations (MACs) per 352 x 352 frame. This repository contains the code of PolypOrient and of
every compared network, the training and evaluation code, the Jetson deployment scripts, and the
data and scripts behind every table and figure of the paper. The trained weights are attached to
release v1.0.

## Results

Dice on the five test sets of the PraNet benchmark. Every network was trained with the same
code and protocol; † marks the ImageNet-pretrained encoder of PraNet. Macro: mean over the five
test sets.

| Model | Params (M) | MACs (G) | CVC-300 | ClinicDB | ColonDB | ETIS | Kvasir | Macro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EGE-UNet | 0.053 | 0.14 | 0.414 | 0.478 | 0.334 | 0.247 | 0.571 | 0.409 |
| DHR-Net | 0.065 | 0.14 | 0.465 | 0.529 | 0.390 | 0.322 | 0.631 | 0.468 |
| MALUNet | 0.177 | 0.16 | 0.385 | 0.500 | 0.345 | 0.285 | 0.585 | 0.420 |
| NanoNet-A | 0.231 | 1.99 | 0.640 | 0.622 | 0.486 | 0.374 | 0.711 | 0.566 |
| MK-UNet | 0.316 | 0.62 | 0.801 | 0.788 | 0.675 | 0.569 | 0.867 | 0.740 |
| ENet | 0.363 | 0.98 | 0.797 | 0.789 | 0.679 | 0.598 | 0.852 | 0.743 |
| TinyU-Net | 0.481 | 3.14 | 0.796 | 0.756 | 0.662 | 0.542 | 0.829 | 0.717 |
| ESPNetv2 | 0.509 | 0.57 | 0.778 | 0.731 | 0.612 | 0.469 | 0.791 | 0.676 |
| EDANet | 0.679 | 2.10 | 0.825 | 0.823 | 0.725 | 0.592 | 0.883 | 0.770 |
| Fast-SCNN | 1.135 | 0.42 | 0.663 | 0.703 | 0.526 | 0.413 | 0.779 | 0.617 |
| CMUNeXt | 3.149 | 14.02 | 0.801 | 0.813 | 0.683 | 0.574 | 0.870 | 0.748 |
| PraNet † | 30.498 | 13.15 | 0.867 | 0.919 | 0.762 | 0.781 | 0.915 | 0.849 |
| U-Net | 31.038 | 103.49 | 0.824 | 0.820 | 0.653 | 0.593 | 0.845 | 0.747 |
| **PolypOrient** | 0.874 | 4.85 | 0.860 | 0.901 | 0.785 | 0.733 | 0.905 | 0.837 |

Zero-shot Dice on the six centres of PolypGen, with the same checkpoints. Macro: mean over the
six centres of the frames with a polyp; pooled: mean over these 1,411 frames; macro, all: mean
over the six centres of all 1,536 frames.

| Model | Macro | Pooled | Macro, all |
|---|---:|---:|---:|
| EGE-UNet | 0.374 | 0.392 | 0.347 |
| DHR-Net | 0.442 | 0.457 | 0.407 |
| MALUNet | 0.391 | 0.408 | 0.360 |
| NanoNet-A | 0.525 | 0.553 | 0.484 |
| MK-UNet | 0.675 | 0.713 | 0.622 |
| ENet | 0.654 | 0.693 | 0.604 |
| TinyU-Net | 0.638 | 0.672 | 0.590 |
| ESPNetv2 | 0.568 | 0.605 | 0.526 |
| EDANet | 0.675 | 0.709 | 0.623 |
| Fast-SCNN | 0.556 | 0.590 | 0.514 |
| CMUNeXt | 0.660 | 0.700 | 0.610 |
| PraNet † | 0.772 | 0.802 | 0.709 |
| U-Net | 0.692 | 0.727 | 0.638 |
| **PolypOrient** | 0.720 | 0.757 | 0.663 |

NVIDIA Jetson Orin Nano (TensorRT, batch 1). Latency: median engine time with the input and
output copies. End-to-end: mean time from a decoded frame to a full-resolution mask, with the
99th percentile in brackets.

| Model | Engine (MB) | Latency FP16 (ms) | Latency FP32 (ms) | End-to-end FP16 (ms) | Power (W) | Energy (mJ) |
|---|---:|---:|---:|---:|---:|---:|
| NanoNet-A | 1.43 | 4.54 | 9.60 | 21.43 (41.0) | 19.95 | 88.4 |
| MK-UNet | 2.60 | 4.94 | 7.93 | 22.37 (41.8) | 17.88 | 86.4 |
| TinyU-Net | 2.27 | 18.36 | 25.70 | 35.72 (54.7) | 18.43 | 336.7 |
| ESPNetv2 | 2.77 | 3.09 | 6.19 | 20.86 (40.1) | 16.59 | 49.0 |
| EDANet | 1.91 | 2.68 | 7.38 | 19.46 (37.6) | 17.61 | 45.1 |
| **PolypOrient** | 14.02 | 2.01 | 8.05 | 18.66 (37.4) | 19.70 | 37.5 |

## Repository layout

```
train.py                 training with the protocol of the paper
test.py                  evaluation on the five test sets
eval_polypgen.py         zero-shot evaluation on PolypGen
select_architecture.py   choice of the PolypOrient variant on development data only
models/                  PolypOrient (polyporient.py), its ablations and every baseline
loss/, utils/            loss, data loading, augmentation, training loop, metrics
tests/                   unit tests
deploy/jetson/           ONNX export and TensorRT measurements on the Jetson Orin Nano
paper/                   data and scripts behind the tables and figures of the paper
notebooks/               Google Colab notebooks for training and for PolypGen
```

## Installation

```bash
git clone https://github.com/nguyenphucvinh111/polyp-segmentation
cd polyp-segmentation
pip install -r requirements.txt
```

The experiments ran on an NVIDIA Tesla T4 GPU. The PolypGen evaluation recorded Python 3.13.18,
PyTorch 2.14.1 and torchvision 0.29.1.

## Data

**Development and test images.** We use the benchmark split of PraNet: 1,450 development images
(900 from Kvasir-SEG and 550 from CVC-ClinicDB) and five test sets, CVC-300 (60 images),
CVC-ClinicDB (62), CVC-ColonDB (380), ETIS-LaribPolypDB (196) and Kvasir (100). The packaged
archive used in the paper is
[`dataset.zip` on Hugging Face](https://huggingface.co/datasets/doantrongthai/Polyp_Segmentation),
revision `02b7a6af20d6b342bd09193d3ede5fc8ada03c9f`. `train.py` and `test.py` download and
extract it into `./data` when the data are missing (`utils/setup_dataset.py`); a `dataset.zip`
placed in the repository folder is used instead of the download.

```
data/
  TrainDataset/images, TrainDataset/masks     1,450 pairs
  TestDataset/<set>/images, <set>/masks       CVC-300, CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB, Kvasir
```

`train.py` holds out 145 of the 1,450 development images (10%) for validation, drawn with
`numpy.random.default_rng(42)`; `paper/data/split/development_split.csv` lists both subsets.
No test image is used to choose a design, an epoch, a threshold or a hyper-parameter.

The images come from Kvasir-SEG [1], CVC-ClinicDB [2], CVC-300 [3], CVC-ColonDB [4] and
ETIS-LaribPolypDB [5]; their terms of use apply.

**PolypGen.** Release v3 of the multi-centre data [6] is distributed through Synapse
(`syn45200214`, file `PolypGen2021_MultiCenterData_v3.zip`), which needs a Synapse account and
acceptance of its terms of use. Extract the archive and the zip files inside it. The evaluation
uses the single frames with a mask of the six centres, C1 to C6 (1,536 pairs, 125 of them with an
empty mask); the video sequences and the negative frames are not used.

## Trained weights

The weights of every network of the paper are attached to
[release v1.0](https://github.com/nguyenphucvinh111/polyp-segmentation/releases/tag/v1.0)
(`SHA256SUMS.txt` lists the checksums). Put the files in `weights/`. Each file holds the model
state dict and the epoch chosen on the validation set (`best_epoch`, `best_dice`).

| Model | Registry name | File | Size (MB) |
|---|---|---|---:|
| PolypOrient | `polyporient` | `polyporient.pth` | 3.4 |
| PraNet | `pranet` | `pranet.pth` | 116.9 |
| U-Net | `unet` | `unet.pth` | 118.5 |
| CMUNeXt | `cmunext` | `cmunext.pth` | 12.2 |
| Fast-SCNN | `fast_scnn` | `fast_scnn.pth` | 4.5 |
| EDANet | `edanet_orig` | `edanet_orig.pth` | 2.7 |
| ESPNetv2 | `espnetv2_orig` | `espnetv2_orig.pth` | 2.1 |
| TinyU-Net | `tinyunet` | `tinyunet.pth` | 2.0 |
| ENet | `enet_orig` | `enet_orig.pth` | 1.6 |
| MK-UNet | `mkunet` | `mkunet.pth` | 1.4 |
| NanoNet-A | `nanonet_orig` | `nanonet_orig.pth` | 1.0 |
| MALUNet | `malunet` | `malunet.pth` | 0.7 |
| EGE-UNet | `egeunet_orig` | `egeunet_orig.pth` | 0.3 |
| DHR-Net | `dhrnet` | `dhrnet.pth` | 0.3 |
| EDANet + ACI (control) | `edanet_eq` | `edanet_eq.pth` | 2.7 |
| w/o RR-Conv | `polyporient_abl_no_rr` | `polyporient_abl_no_rr.pth` | 3.4 |
| w/o ACI | `polyporient_abl_no_aci` | `polyporient_abl_no_aci.pth` | 3.4 |
| w/o FoV-Std | `polyporient_abl_no_fov` | `polyporient_abl_no_fov.pth` | 3.4 |
| 4 orientations | `polyporient_abl_c4` | `polyporient_abl_c4.pth` | 3.4 |
| Std. over all pixels | `polyporient_abl_global_std` | `polyporient_abl_global_std.pth` | 3.4 |
| Independent kernels, same width | `polyporient_abl_no_rr_wide` | `polyporient_abl_no_rr_wide.pth` | 26.8 |

## Training

```bash
python train.py --model polyporient
```

The defaults are the protocol of the paper, the same for every network: Adam with a learning
rate of 1e-4 and no weight decay, a tenfold decay at epochs 50 and 100, 100 epochs with batches of
eight 352 x 352 images, a random rescale of each batch by 0.75, 1 or 1.25, gradient values clipped
to 0.5, automatic mixed precision and the structure loss of PraNet summed over every supervised
output. The checkpoint with the best validation Dice is kept, and the five test sets are scored
once, after training. Any registry name of the table above can replace `polyporient`.

Outputs: `logs/<model>/train_log.csv`, `snapshots/<model>/best.pth` and
`results/<model>/metrics.csv`. `--output_root` sets the folder (for example a mounted Google
Drive) and `--resume snapshots/<model>/last.pth` continues an interrupted run.

`select_architecture.py` reproduces the choice of the PolypOrient variant (kernel type and input
standardization) before the main runs. It uses the development images only: a validation task on
the usual split and a cross-hospital task that trains on the 900 Kvasir images and scores the 550
ClinicDB images.

## Evaluation

```bash
python test.py --model polyporient --weights weights/polyporient.pth
```

`test.py` prints Dice, IoU, recall, precision, specificity, HD95, weighted F-measure, S-measure,
E-measure and MAE for each test set and saves the predicted masks to `results/`. Each prediction
is resized to its mask, passed through a sigmoid, min-max normalized and thresholded at 0.5.

PolypGen:

```bash
python eval_polypgen.py --polypgen <extracted PolypGen2021_MultiCenterData_v3> \
    --weights weights --train_images data/TrainDataset/images --out results/polypgen \
    --reference paper/data/polypgen
```

The script writes one row per frame for every network and, with `--reference`, compares every
frame with the per-frame results of the paper. `notebooks/polypgen_colab.ipynb` runs it on Google
Colab; it reads a Synapse access token from a Colab secret named `SYNAPSE_TOKEN`.

## Jetson Orin Nano

`deploy/jetson/README.md` describes the ONNX export, the TensorRT engines and the measurements.

## Tables and figures

`paper/README.md` lists the data files and the scripts that produce every table and figure.

## Tests

```bash
python -m unittest discover -s tests -t .
```

## Citation

The citation will be added when the paper is published.

## License

The code of this repository is released under the MIT License (`LICENSE`). Some baselines in
`models/` follow the code of their authors and keep their terms; see `THIRD_PARTY_NOTICES.md`.
PraNet and Res2Net are for research and non-commercial use only. The weights were trained on
Kvasir-SEG and CVC-ClinicDB; use them in accordance with the terms of these datasets.

## Acknowledgements

The training code is derived from that of PraNet. We thank the authors of the datasets and of the
compared networks for making their work available.

## References

1. D. Jha et al., Kvasir-SEG: A segmented polyp dataset, MultiMedia Modeling, 2020, pp. 451-462. https://doi.org/10.1007/978-3-030-37734-2_37
2. J. Bernal et al., WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency maps from physicians, Comput. Med. Imaging Graph. 43 (2015) 99-111. https://doi.org/10.1016/j.compmedimag.2015.02.007
3. D. Vázquez et al., A benchmark for endoluminal scene segmentation of colonoscopy images, J. Healthc. Eng. 2017 (2017) 1-9. https://doi.org/10.1155/2017/4037190
4. N. Tajbakhsh, S. R. Gurudu, J. Liang, Automated polyp detection in colonoscopy videos using shape and context information, IEEE Trans. Med. Imaging 35 (2) (2016) 630-644. https://doi.org/10.1109/TMI.2015.2487997
5. J. Silva et al., Toward embedded detection of polyps in WCE images for early diagnosis of colorectal cancer, Int. J. Comput. Assist. Radiol. Surg. 9 (2) (2014) 283-293. https://doi.org/10.1007/s11548-013-0926-3
6. S. Ali et al., A multi-centre polyp detection and segmentation dataset for generalisability assessment, Sci. Data 10 (2023). https://doi.org/10.1038/s41597-023-01981-y
7. D.-P. Fan et al., PraNet: Parallel reverse attention network for polyp segmentation, MICCAI 2020, pp. 263-273. https://doi.org/10.1007/978-3-030-59725-2_26
