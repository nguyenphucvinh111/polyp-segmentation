# Third-party notices

Some baselines in `models/` follow the official code of their authors closely. The
licences of that code are reproduced in `licenses/`.

| File | Follows | Licence |
|---|---|---|
| `models/pidnet_s_orig.py` | https://github.com/XuJiacong/PIDNet (`models/pidnet.py`, `models/model_utils.py`) | MIT, Copyright (c) 2022 Jiacong Xu, `licenses/PIDNet-LICENSE` |
| `models/espnetv2_orig.py` | https://github.com/sacmehta/ESPNetv2 (`segmentation/cnn/`) | MIT, Copyright (c) 2018 Sachin Mehta, `licenses/ESPNetv2-LICENSE` |
| `models/egeunet_orig.py` | https://github.com/JCruan519/EGE-UNet (`models/egeunet.py`) | Apache License 2.0, `licenses/EGE-UNet-LICENSE`; the changes are listed in the file's docstring |
| `models/mkunet.py` | https://github.com/SLDGroup/MK-UNet (`mkunet_network.py`, commit 2fa8b23) | BSD 3-Clause, Copyright (c) 2025 System Level Design Group, `licenses/MK-UNet-LICENSE`; the changes are listed in the file's docstring |
| `models/tinyunet.py` | https://github.com/ChenJunren-Lab/TinyU-Net (`TinyU-Net.py`, commit 1fd568b) | MIT, Copyright (c) 2024 Chen Junren, `licenses/TinyU-Net-LICENSE` |

The other `*_orig` files are written for this repository from published descriptions:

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
