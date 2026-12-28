# Third-party notices

Several baselines in `models/` follow the code released by their authors. These files keep
their authors' terms and are not covered by the `LICENSE` of this repository. The licence
texts are in `licenses/`.

## Code under an open-source licence

| File | Source | Licence |
|---|---|---|
| `models/cmunext.py` | https://github.com/FengheTan9/CMUNeXt (`network/CMUNeXt.py`) | MIT, Copyright (c) 2023 Fenghe Tang, `licenses/CMUNeXt-LICENSE` |
| `models/egeunet_orig.py` | https://github.com/JCruan519/EGE-UNet (`models/egeunet.py`) | Apache License 2.0, `licenses/EGE-UNet-LICENSE` |
| `models/espnetv2_orig.py` | https://github.com/sacmehta/ESPNetv2 (`segmentation/cnn/`) | MIT, Copyright (c) 2018 Sachin Mehta, `licenses/ESPNetv2-LICENSE` |
| `models/fast_scnn.py` | https://github.com/Tramac/Fast-SCNN-pytorch | Apache License 2.0, `licenses/Fast-SCNN-pytorch-LICENSE` |
| `models/mkunet.py` | https://github.com/SLDGroup/MK-UNet (`mkunet_network.py`, commit 2fa8b23) | BSD 3-Clause, Copyright (c) 2025 System Level Design Group, `licenses/MK-UNet-LICENSE` |
| `models/tinyunet.py` | https://github.com/ChenJunren-Lab/TinyU-Net (`TinyU-Net.py`, commit 1fd568b) | MIT, Copyright (c) 2024 Chen Junren, `licenses/TinyU-Net-LICENSE` |

### Changes to the adapted files

`models/egeunet_orig.py` keeps the architecture, the module names, the initialisation and
the official configuration (`c_list = [8, 16, 24, 32, 48, 64]`, `bridge = True`,
`gt_ds = True`). Changes:

* The network returns logits instead of sigmoid probabilities, as the other models do.
  The loss applies the sigmoid.
* In training it returns the five deep-supervision maps followed by the final map
  (official order: `gt_pre5` ... `gt_pre1`, then `out`). In evaluation it returns only
  the final map. The official loss weights the side outputs 0.1 to 0.5; the shared recipe
  weights every output 1.
* The prints and the unused timm and einops imports are removed. `trunc_normal_` was only
  used for `nn.Linear`, which the network does not have.

`models/fast_scnn.py`: one output class by default for the binary polyp mask, and the
forward pass returns the logits map (with `aux = True`, the auxiliary map first and the
final map last).

`models/mkunet.py` keeps the architecture, the module names and the initialisation. The
official file has three classes that differ only in their default channels; here one class
takes the channels, and `mkunet` uses the paper's main widths `[16, 32, 64, 96, 160]`.
Changes:

* The network returns the logits tensor instead of a one-element list. The official
  trainer and tester both use only that element.
* timm is not imported: `named_apply` is re-implemented with the same traversal, and
  `trunc_normal_tf_` was only reached by a scheme the network never selects.
* `F.interpolate(..., mode='bilinear')` is written with `align_corners=False`, the default
  the official call relies on.

`models/tinyunet.py` keeps the architecture, the module names, the BN settings, the bicubic
upsampling and PyTorch's default initialisation. Changes:

* `num_classes` defaults to 1: the binary polyp mask is trained with the shared
  `structure_loss` on one logit map. The official default is 2.
* The `__main__` profiling block and its thop and torchsummary imports are removed.

## Code whose authors give no open-source licence

* `models/malunet.py` follows the official code of MALUNet
  (https://github.com/JCruan519/MALUNet). That repository has no licence file, and its
  README states no licence.
* `models/pranet.py` follows the official code of PraNet
  (https://github.com/DengPingFan/PraNet). Its README states that the code is free for
  research and education use only, and that commercial use needs formal permission first.
* `models/_backbone/res2net.py` follows the Res2Net-50 v1b code of
  https://github.com/Res2Net/Res2Net-PretrainedModels. Its README releases the code under
  the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence, for
  non-commercial use only.

These files are included for research use only, under the terms of their authors.

## Written for this repository

* `models/enet_orig.py` is a PyTorch re-implementation of the layer structure in the
  authors' Torch7 code (https://github.com/e-lab/ENet-training). No code is copied.
* `models/nanonet_orig.py` is a PyTorch re-implementation of the network described by
  the official Keras code (https://github.com/DebeshJha/NanoNet). No code is copied.
* `models/edanet_orig.py` follows the paper and the layer table of
  https://github.com/shaoyuanlo/EDANet, which releases no code.
* `models/dhrnet.py` re-implements the network of the authors' `DHR_Net.py`
  (https://github.com/Phil-y/DHR-Net, commit 99ea02b), whose repository has no licence file.
  The code is written for this repository; it keeps the layer structure, the layer names and
  the initialisation of the authors' network, so that its state dict loads unchanged.
