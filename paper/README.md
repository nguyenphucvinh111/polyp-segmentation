# Data and scripts of the paper

This folder holds the measurements behind the tables and figures of the paper and the scripts that
produce them. Run the commands from this folder. In the commands, `..` is the repository root,
`../data` the dataset folder of the main README and `../weights` the folder of the released weights.

## Data

| Path | Content |
|---|---|
| `data/baseline_metrics_seed42.csv` | one row per network: registry name, venue, pretraining, parameters, MACs at 352 x 352, the epoch chosen on the validation set, its validation Dice, and the ten metrics on each test set as printed by the training run |
| `data/split/development_split.csv` | the 1,305 training and 145 validation images |
| `data/per_image_dice/<model>.csv` | Dice of every test image (798 rows) for each network and ablation variant |
| `data/ablation_report/summary.csv` | the ablation: complexity, validation Dice, test Dice and the paired comparison with the full model |
| `data/stats/` | paired tests on the test sets, near-duplicate and polyp-size analyses |
| `data/dedup_audit/` | candidate near-duplicate pairs between development and test images (perceptual-hash distance and pixel correlation) and the pairs confirmed as duplicates |
| `data/extra/` | boundary metrics, mask rules and image descriptors per test image; the validation thresholds `val_<model>.json`; the equivariance check |
| `data/measure/` | parameter and MAC counts, kernel motion, per-stage cost, agreement under transformed views |
| `data/edge/` | the Jetson Orin Nano measurements (`edge_summary.csv`) and the device configuration |
| `data/polypgen/` | per-frame PolypGen results (`per_image_dice.csv`, `maskrule_per_frame.csv`) and their summaries |
| `data/figure3_selection.csv` | the frames and Dice values shown in Figure 3 |

The PolypGen files were produced on Google Colab. `eval_polypgen.py` in the repository root recomputes
every per-frame value from the released weights and, with `--reference data/polypgen`, compares it with
these files. The `sha256` fields of the files in `data/polypgen/` are the checksums of the training
checkpoints loaded on Colab. The released weight files hold the same network tensors and only the
checkpoint metadata, so their checksums differ.

## Tables

```bash
python -I scripts/make_tables.py
python -I scripts/analyse_extra.py
python -I scripts/polypgen_maskrule.py
```

`make_tables.py` writes the data tables of the paper to `tables/` and most supplementary tables to
`supplementary/tables/`. `analyse_extra.py` writes the supplementary tables on boundary accuracy, mask
rules and image properties, and `polypgen_maskrule.py` the table of mask rules on PolypGen together with
`data/polypgen/maskrule_summary.json`.

The summaries these tables read can be recomputed from the per-image files:

```bash
python -I scripts/stats.py .. data/per_image_dice data/dedup_audit ../data data/stats
python -I scripts/polypgen_stats.py data/polypgen/per_image_dice.csv . <out folder>
python -I scripts/polypgen_sizes.py .
python -I scripts/ablation_summary.py .. data/per_image_dice ../weights data/ablation_report/summary.csv
```

`stats.py` gives the paired tests on the test sets (95% bootstrap intervals, sign-flip tests and Holm
adjustment) and the near-duplicate and polyp-size analyses. `polypgen_stats.py` gives the per-centre
tables, the paired tests and the summary of PolypGen; it writes to the folder given as third argument.

## Figures

| Figure | Command |
|---|---|
| 1 | `python -I scripts/fig_module.py .. ../data ../weights/polyporient.pth figures/Figure_1.pdf` |
| 2 | `python -I scripts/fig_arch.py .. ../data ../weights/polyporient.pth figures/Figure_2.pdf` |
| 3 | `python -I scripts/fig_cases.py .. ../data data/per_image_dice ../weights figures/Figure_3.pdf` |
| 4 | `python -I scripts/fig_pareto.py data/baseline_metrics_seed42.csv data/edge/edge_summary.csv figures` |
| 5 | `python -I scripts/fig_mechanism.py data figures/Figure_5.pdf` |
| 6 | `python -I scripts/fig_size.py data/stats/sizes.csv data/polypgen/sizes.csv figures/Figure_6.pdf` |
| S1-S3 | `python -I scripts/fig_grid.py .. ../data data/per_image_dice supplementary/figures ../weights ../weights` |
| S4, S5 | `python -I scripts/fig_cam.py .. ../data ../weights/polyporient.pth supplementary/figures` |
| S6 | `python -I scripts/fig_polypgen.py data/polypgen supplementary/figures` |

`fig_style.py` holds the shared look of the figures and uses the Latin Modern fonts in `scripts/fonts/`.
Figure S7 shows four PolypGen frames with the predictions of the networks; it was drawn from a figure of
the Colab evaluation and is not reproduced here. Its frames are listed in
`data/polypgen/qualitative_selection.csv`, and their Dice values are in `data/polypgen/per_image_dice.csv`.

## Measurements from the weights

These scripts recompute the per-image data from the weights and the images (CPU):

```bash
python -I scripts/make_split.py ../data data/split/development_split.csv
python -I scripts/fig_scores.py .. ../data data/per_image_dice polyporient=../weights/polyporient.pth
python -I scripts/predict_extra.py .. ../data . polyporient=../weights/polyporient.pth
python -I scripts/predict_extra.py .. ../data . --describe
python -I scripts/complexity_motion.py .. ../weights ../weights data/measure
python -I scripts/views_fixed.py .. ../data data/measure/views.csv polyporient=../weights/polyporient.pth
python -I scripts/equivariance_check.py .. ../data . ../weights/polyporient.pth
```

`fig_scores.py`, `predict_extra.py` and `views_fixed.py` take any number of `name=checkpoint` pairs.
