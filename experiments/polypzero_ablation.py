"""The ablation study of PolypZero (``polypzero_c8_in``); the variants are in models/polypzero_ablation.py.

    python experiments/polypzero_ablation.py adopt  --output_root OUT --checkpoint X.pth --notebook X.ipynb
    python experiments/polypzero_ablation.py adopt  --output_root OUT --folder DIR     # every X.pth beside an X.ipynb
    python experiments/polypzero_ablation.py status --output_root OUT
    python experiments/polypzero_ablation.py train  --output_root OUT --phases A B
    python experiments/polypzero_ablation.py score  --output_root OUT --data_root ./data
    python experiments/polypzero_ablation.py report --output_root OUT
    python experiments/polypzero_ablation.py motion --output_root OUT
    python experiments/polypzero_ablation.py views  --output_root OUT --data_root ./data

OUT is the --output_root of train.py (on Colab /content/drive/MyDrive/polyp_runs).

adopt   brings in a run trained elsewhere with the baselines' command, e.g. in a Colab
        notebook running ``python train.py --model polypzero_abl_no_rr --seeds 42 --no_periodic``,
        as the run train would have made (pzabl_no_rr_seed42, or polypzero_c8_in_seed<S> for
        the full model). The model and seed are read from the notebook's printed output, which
        must also show the shared recipe, the 1305/145 split and 100 epochs; the checkpoint
        must be its best epoch. The printed test table becomes metrics.csv. Nothing is retrained.
train   runs train.py exactly as for the baselines, one variant and seed at a time:
            python train.py --model polypzero_abl_<variant> --seeds S --no_periodic
                            --run_name pzabl_<variant>_seed<S> --output_root OUT
        A finished run is skipped and an interrupted one resumed. The full model is not
        trained here: its runs are polypzero_c8_in_seed<S>, from polypzero_c8_in_colab.ipynb.
score   Dice and IoU of every test image, from best.pth through the Evaluator code that
        wrote metrics.csv. Nothing is written unless the means reproduce metrics.csv.
report  mean and deviation over seeds; the paired difference to the full model with a
        bootstrap interval and a sign-flip test over test images (Holm-corrected); the
        effects of the 2 x 2 x 2 design; checks that every run used the same recipe and
        split; a LaTeX table. Test results are only reported, never used to choose.
motion  how far training turned the kernels from their random start, beside the formula
        cos = 1 / sqrt(1 + lr^2 T / sigma^2). Reads checkpoints only.
views   the 145 validation images only: agreement of a prediction with itself when the
        image is turned (by 90 degrees and by angles in between), flipped, recoloured or
        framed in black.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from models import get_model, list_models  # noqa: E402

list_models()    # fill the registry before one model file is imported on its own

from models.polypzero_ablation import ABLATIONS, FACTORIAL, named_kernels  # noqa: E402
from utils.metrics import MetricCalculator, dice_score, iou_score  # noqa: E402

FULL_MODEL = 'polypzero_c8_in'
SEEDS = (42, 3407, 1234)
PHASES = {
    'A': ('no_rr', 'no_aci', 'no_fov'),                     # one proposed component removed
    'B': ('c4', 'global_std', 'no_rr_wide'),               # the obvious alternative to each component
    'C': ('sigma_1e-3', 'sigma_1e-2', 'gain_1', 'no_ds'),  # the constants of ACI; deep supervision
    'D': ('plain', 'rr_only', 'aci_only', 'fov_only'),     # the rest of the 2 x 2 x 2 design
}
VARIANTS = [variant for phase in PHASES.values() for variant in phase]
GROUPS = {'A': 'Remove one component', 'B': 'Alternative designs', 'C': 'Constants of ACI; supervision',
          'D': 'Components alone (2x2x2 design)'}
LABELS = {
    'full': 'PolypZero (full)',
    'no_rr': 'w/o RR-Conv (independent kernels, same params)',
    'no_aci': 'w/o ACI (PyTorch default init)',
    'no_fov': 'w/o FoV-Std',
    'c4': 'RR-Conv with 4 orientations (same params)',
    'global_std': 'FoV-Std over all pixels',
    'no_rr_wide': 'Independent kernels, same widths (8x params)',
    'sigma_1e-3': r'ACI with $\sigma=0.001$',
    'sigma_1e-2': r'ACI with $\sigma=0.01$',
    'gain_1': 'ACI with head gain 1',
    'no_ds': 'w/o deep supervision',
    'plain': 'None of the three',
    'rr_only': 'RR-Conv only',
    'aci_only': 'ACI only',
    'fov_only': 'FoV-Std only',
}
TEST_SETS = ('CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir')   # Evaluator.TEST_SETS
SHORT = {'CVC-300': 'CVC-300', 'CVC-ClinicDB': 'ClinicDB', 'CVC-ColonDB': 'ColonDB',
         'ETIS-LaribPolypDB': 'ETIS', 'Kvasir': 'Kvasir'}
SEEN = ('CVC-ClinicDB', 'Kvasir')    # the training images come from these two collections
STEPS_PER_EPOCH = 163                # 1305 training images in batches of 8, the last partial batch dropped
MAY_DIFFER = {'model', 'run_name', 'seed', 'seeds', 'resume', 'output_root', 'data_root'}


# Runs ---------------------------------------------------------------------------------------

def model_name(variant):
    return FULL_MODEL if variant == 'full' else f'polypzero_abl_{variant}'


def run_name(variant, seed):
    return f'{FULL_MODEL}_seed{seed}' if variant == 'full' else f'pzabl_{variant}_seed{seed}'


def run_state(out, run):
    """('done', None), ('resume', checkpoint) or ('new', None), as train.py sees the run."""
    out = Path(out)
    if (out / 'results' / run / 'metrics.csv').is_file():
        return 'done', None
    folder = out / 'snapshots' / run
    for name in ('last.pth', 'best.pth', f'best_{run}.pth'):
        if (folder / name).is_file():
            return 'resume', folder / name
    return 'new', None


def plan(phases, seeds, variants=None):
    """(variant, seed) in training order: phase by phase, then seed by seed."""
    unknown = set(variants or ()) - set(VARIANTS)
    if unknown:
        raise ValueError(f'Unknown variants: {sorted(unknown)}')
    return [(variant, seed) for phase in phases for seed in seeds for variant in PHASES[phase]
            if not variants or variant in variants]


def train_command(variant, seed, out, checkpoint=None, python=sys.executable):
    """The baselines' command, with only the model and run name changed."""
    command = [python, 'train.py', '--model', model_name(variant), '--seeds', str(seed), '--no_periodic',
               '--run_name', run_name(variant, seed), '--output_root', str(out)]
    return command + ['--resume', str(checkpoint)] if checkpoint else command


def commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def train(out, phases, seeds, variants=None, dry_run=False):
    out = Path(out)
    for seed in seeds:
        if run_state(out, run_name('full', seed))[0] != 'done':
            print(f'note: {run_name("full", seed)} has no metrics.csv yet; it comes from polypzero_c8_in_colab.ipynb')
    for variant, seed in plan(phases, seeds, variants):
        run = run_name(variant, seed)
        status, checkpoint = run_state(out, run)
        if status == 'done':
            print(f'done     {run}')
            continue
        log = out / 'logs' / run / 'train_log.csv'
        if status == 'new' and log.is_file():          # stopped before the first checkpoint
            stale = log.with_name(f'train_log.stale-{time.strftime("%Y%m%d-%H%M%S")}.csv')
            print(f'set aside {log} as {stale.name}')
            if not dry_run:
                log.rename(stale)
        command = train_command(variant, seed, out, checkpoint)
        print(f'{"resume" if checkpoint else "start":8s} {run}\n         {" ".join(command)}', flush=True)
        if dry_run:
            continue
        (out / 'logs').mkdir(parents=True, exist_ok=True)
        with (out / 'logs' / 'polypzero_ablation_runs.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'run': run, 'variant': variant, 'seed': seed, 'commit': commit(),
                                     'command': command, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}) + '\n')
        subprocess.run(command, cwd=REPO, check=True)
        if run_state(out, run)[0] != 'done':
            raise SystemExit(f'{run} stopped before metrics.csv was written; run the same command again to resume it')


def status(out, seeds):
    out = Path(out)
    print(f'{"variant":12s} ' + ' '.join(f'{seed:>14d}' for seed in seeds))
    for variant in ['full', *VARIANTS]:
        cells = []
        for seed in seeds:
            state, _ = run_state(out, run_name(variant, seed))
            scored = (out / 'results' / run_name(variant, seed) / 'per_image.csv').is_file()
            cells.append(f'{state + (" +images" if scored else ""):>14s}')
        print(f'{variant:12s} ' + ' '.join(cells))


# Reading runs -------------------------------------------------------------------------------

def read_metrics(path):
    """{dataset: {metric: value}} from an Evaluator metrics.csv."""
    with Path(path).open(newline='', encoding='utf-8') as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    table = {row[0]: {key: float(value) for key, value in zip(header[1:], row[1:]) if value != ''}
             for row in rows[1:] if row}
    missing = set(TEST_SETS) - set(table)
    if missing:
        raise ValueError(f'{path} has no row for {sorted(missing)}')
    return table


def read_per_image(path):
    """{(dataset, image): (dice, iou)}."""
    with Path(path).open(newline='', encoding='utf-8') as handle:
        return {(row['dataset'], row['image']): (float(row['dice']), float(row['iou']))
                for row in csv.DictReader(handle)}


def read_config(out, run):
    path = Path(out) / 'logs' / f'{run}_config.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def read_adopted(out, run):
    path = Path(out) / 'logs' / f'{run}_adopted.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def best_validation(out, run):
    """(best validation mDice, its epoch, number of epochs logged), from train_log.csv or an adopted log."""
    path = Path(out) / 'logs' / run / 'train_log.csv'
    if path.is_file():
        with path.open(newline='', encoding='utf-8') as handle:
            rows = {int(row['epoch']): float(row['mDice']) for row in csv.DictReader(handle)}  # a resumed epoch counts once
    elif read_adopted(out, run):
        rows = {int(epoch): value for epoch, value in read_adopted(out, run)['validation'].items()}
    else:
        return float('nan'), 0, 0
    if not rows:
        return float('nan'), 0, 0
    epoch = max(rows, key=lambda e: (rows[e], -e))
    return rows[epoch], epoch, len(rows)


def collect(out, seeds, variants):
    runs = {}
    for variant in variants:
        for seed in seeds:
            run = run_name(variant, seed)
            folder = Path(out) / 'results' / run
            if not (folder / 'metrics.csv').is_file():
                continue
            per_image = folder / 'per_image.csv'
            runs[variant, seed] = dict(
                run=run, metrics=read_metrics(folder / 'metrics.csv'), config=read_config(out, run),
                adopted=read_adopted(out, run), validation=best_validation(out, run),
                per_image=read_per_image(per_image) if per_image.is_file() else None)
    return runs


def audit(runs):
    """(problems, notes): what would make a comparison unfair, and what could not be checked."""
    problems, notes = [], []
    ordered = sorted(runs.items(), key=lambda item: (item[0][0] != 'full', item[0]))
    reference = next(((entry['run'], entry['config']) for _, entry in ordered if entry['config']), None)
    for (variant, seed), entry in ordered:
        run, config, adopted = entry['run'], entry['config'], entry['adopted']
        if entry['validation'][2] != 100:
            problems.append(f'{run}: {entry["validation"][2]} epochs logged, not 100')
        settings = config['config'] if config else (adopted or {}).get('config')
        if settings is None:
            problems.append(f'{run}: logs/{run}_config.json is missing, recipe and split unchecked')
            continue
        if settings.get('model') != model_name(variant):
            problems.append(f'{run}: trained {settings.get("model")}, expected {model_name(variant)}')
        if int(settings.get('seed', -1)) != seed:
            problems.append(f'{run}: seed {settings.get("seed")}, expected {seed}')
        if config is None:
            notes.append(f'{run}: trained outside this study; model, seed, recipe, 100 epochs and the '
                         f'{adopted["pairs"][0]}/{adopted["pairs"][1]} split were read from '
                         f'{Path(adopted["notebook"]).name} (train.py does not print the image lists)')
        if reference is None or reference[0] == run:
            continue
        base_run, base = reference
        keys = set(settings) | set(base['config']) if config else set(settings) & set(base['config'])
        for key in sorted(keys - MAY_DIFFER):
            if settings.get(key) != base['config'].get(key):
                problems.append(f'{run}: {key}={settings.get(key)!r} but {base_run} has {base["config"].get(key)!r}')
        for part in ('train', 'validation') if config else ():
            if [Path(p).name for p in config.get(part, [])] != [Path(p).name for p in base.get(part, [])]:
                problems.append(f'{run}: its {part} images differ from those of {base_run}')
    return problems, notes


# Adopting a run trained elsewhere ----------------------------------------------------------

def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def notebook_log(path):
    """What train.py printed in a Colab notebook that ran it once: settings, epochs, test table."""
    cells = json.loads(Path(path).read_text(encoding='utf-8'))['cells']
    text = '\n'.join(''.join(output.get('text', '')) for cell in cells if cell['cell_type'] == 'code'
                     for output in cell.get('outputs', []) if output.get('output_type') == 'stream')
    text = text.replace('\r', '\n')                   # progress bars rewrite their line

    def last(pattern):
        found = re.findall(pattern, text, re.M)
        if not found:
            raise ValueError(f'{path}: no printed line matches {pattern!r}')
        return found[-1]

    model, loss, seed = last(r'^Model: (\S+) \| Loss: (\S+) \| Seed: (\d+)')
    recipe, scheduler = last(r'^Recipe: (\S+) \| Scheduler: (\S+)')
    lr, epochs, batch = last(r'^LR: (\S+) \| Epochs: (\d+) \| Batch: (\d+)')
    columns = [c.strip() for c in last(r'^\|\s+\|((?:\s*mDice\s*\|).*)\|\s*$').split('|')]
    test = {}
    for name, values in re.findall(r'^\|\s*(' + '|'.join(TEST_SETS) + r'|Mean)\s*\|(.+)\|\s*$', text, re.M):
        test[name] = dict(zip(columns, (float(v) for v in values.split('|'))))       # the last table wins
    return dict(
        config=dict(model=model, loss=loss, seed=int(seed), recipe=recipe, scheduler=scheduler, lr=float(lr),
                    epochs=int(epochs), batchsize=int(batch)),
        resolution=last(r'^Resolution: (.+)$'),
        copypaste=float(last(r'^\[Data\] Copy-paste probability: (\S+)')),
        pairs=[int(v) for v in last(r'^\[Data\] Training pairs: (\d+) \| Validation pairs: (\d+)')],
        validation={int(e): float(d) for e, d in re.findall(r'^\[Epoch (\d+)\] Train Loss: \S+ \| Val mDice: (\S+)',
                                                            text, re.M)},
        best_epoch=int(last(r'New best model at epoch (\d+) with mDice=')),
        commit=(re.findall(r'^commit ([0-9a-f]{7,40})\b', text, re.M) or [None])[-1],   # if the notebook printed it
        test=test)


def variant_of(model):
    """The variant a registered model name stands for."""
    if model == FULL_MODEL:
        return 'full'
    variant = model[len('polypzero_abl_'):] if model.startswith('polypzero_abl_') else None
    if variant not in VARIANTS:
        raise ValueError(f'{model} is neither {FULL_MODEL} nor an ablation variant polypzero_abl_<name>')
    return variant


def adopt(out, checkpoint, notebook):
    """Bring a run trained elsewhere into OUT under the name train would have given it."""
    out, log = Path(out), notebook_log(notebook)
    variant, seed = variant_of(log['config']['model']), log['config']['seed']
    run = run_name(variant, seed)
    expected = dict(loss='structure_loss', recipe='baseline', scheduler='step', lr=1e-4, epochs=100, batchsize=8)
    problems = [f'{key} is {log["config"][key]!r}, expected {value!r}' for key, value in expected.items()
                if log['config'][key] != value]
    if log['copypaste'] != .35:
        problems.append(f'copy-paste probability {log["copypaste"]}, expected 0.35')
    if log['pairs'] != [1305, 145]:
        problems.append(f'{log["pairs"][0]}/{log["pairs"][1]} training/validation images, expected 1305/145')
    if not log['resolution'].startswith('352x352 (Stochastic Multi-scale'):
        problems.append(f'resolution "{log["resolution"]}", expected 352x352 with stochastic multi-scale')
    if sorted(log['validation']) != list(range(1, 101)):
        problems.append(f'{len(log["validation"])} epochs printed, expected epochs 1 to 100')
    if set(log['test']) != {*TEST_SETS, 'Mean'} or any('mDice' not in row or 'mIoU' not in row
                                                       for row in log['test'].values()):
        problems.append('the printed test table is incomplete')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = get_model(model_name(variant))
    if saved.get('model_architecture') != getattr(model, 'checkpoint_architecture', None):
        problems.append(f'the checkpoint is of architecture {saved.get("model_architecture")!r}, '
                        f'{model_name(variant)} is {getattr(model, "checkpoint_architecture", None)!r}')
    model.load_state_dict(saved['state_dict'])                          # strict: every tensor must fit
    if saved.get('epoch') != log['best_epoch']:
        problems.append(f'the checkpoint is from epoch {saved.get("epoch")}, the best epoch printed is {log["best_epoch"]}')
    elif abs(saved['metrics']['mDice'] - log['validation'][saved['epoch']]) > 5e-5:
        problems.append(f'the checkpoint has validation mDice {saved["metrics"]["mDice"]:.4f}, '
                        f'the notebook printed {log["validation"][saved["epoch"]]:.4f}')
    if problems:
        raise ValueError(f'{notebook} cannot be adopted as {run}: ' + '; '.join(problems))

    target = out / 'snapshots' / run / 'best.pth'
    if target.is_file() and file_hash(target) != file_hash(checkpoint):
        raise FileExistsError(f'{target} already holds another checkpoint')
    metrics = out / 'results' / run / 'metrics.csv'
    if metrics.is_file() and {d: round(read_metrics(metrics)[d]['mDice'], 4) for d in TEST_SETS} != \
            {d: log['test'][d]['mDice'] for d in TEST_SETS}:
        raise FileExistsError(f'{metrics} already holds other results')
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        shutil.copyfile(checkpoint, target)
    if not metrics.is_file():
        metrics.parent.mkdir(parents=True, exist_ok=True)
        names = list(log['test']['Mean'])
        with metrics.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['', *names])
            writer.writerows([name, *(log['test'][name][c] for c in names)] for name in (*TEST_SETS, 'Mean'))
    record = dict(log, run=run, checkpoint=str(checkpoint), checkpoint_sha256=file_hash(checkpoint),
                  notebook=str(notebook), notebook_sha256=file_hash(notebook),
                  time=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    (out / 'logs' / f'{run}_adopted.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(f'adopted {run}: epoch {saved["epoch"]}, validation mDice {saved["metrics"]["mDice"]:.4f}, '
          f'test mDice {log["test"]["Mean"]["mDice"]:.4f} (mean of five)')
    return record


def adopt_folder(out, folder):
    """Adopt every X.pth that has an X.ipynb beside it; report the pairs that cannot be adopted."""
    records, failures = [], []
    for checkpoint in sorted(Path(folder).glob('*.pth')):
        notebook = checkpoint.with_suffix('.ipynb')
        if not notebook.is_file():
            failures.append(f'{checkpoint.name}: no {notebook.name} beside it')
            continue
        try:
            records.append(adopt(out, checkpoint, notebook))
        except (ValueError, FileExistsError, RuntimeError) as error:
            failures.append(f'{checkpoint.name}: {error}')
    for failure in failures:
        print(f'not adopted: {failure}')
    return records, failures


# Scoring every test image -------------------------------------------------------------------

class PerImage(MetricCalculator):
    """MetricCalculator restricted to Dice and IoU, keeping the value of every image."""

    def __init__(self):
        self.finished = []
        super().__init__()

    def update(self, pred, gt):
        pred = np.clip(pred.squeeze(), 0.0, 1.0).astype(np.float64)         # as MetricCalculator.update
        gt = (np.clip(gt.squeeze(), 0.0, 1.0) > 0.5).astype(np.float64)
        self.dices.append(dice_score(pred, gt))
        self.ious.append(iou_score(pred, gt))

    def get_results(self):
        self.finished.append((list(self.dices), list(self.ious)))
        return {'mDice': float(np.mean(self.dices)), 'mIoU': float(np.mean(self.ious))}


def data_folder(data_root, part):
    root = Path(data_root)
    if not (root / part).is_dir():
        from utils.setup_dataset import setup_dataset
        root = Path(setup_dataset(str(root)))
    return root


def score_run(out, variant, seed, data_root, device, tolerance=1e-3):
    """Write results/<run>/per_image.csv; return the largest gap to metrics.csv."""
    from utils.checkpoint import Checkpointer
    from utils.dataloader import TestDataset
    from utils.evaluator import Evaluator

    out, root = Path(out), data_folder(data_root, 'TestDataset')
    for dataset in TEST_SETS:
        if not (root / 'TestDataset' / dataset / 'images').is_dir():
            raise FileNotFoundError(f'{root / "TestDataset" / dataset} is missing')
    run = run_name(variant, seed)
    reported = read_metrics(out / 'results' / run / 'metrics.csv')
    config = read_config(out, run)
    if config and config['config'].get('model') != model_name(variant):
        raise ValueError(f'{run} was trained as {config["config"].get("model")}, not {model_name(variant)}')
    model = get_model(model_name(variant))
    Checkpointer.load(model, str(out / 'snapshots' / run / 'best.pth'), device=device)
    evaluator = Evaluator(data_root=str(root), model=model, device=device, testsize=352)
    evaluator.metrics = recorder = PerImage()
    evaluator.evaluate_all()
    rows, gap = [], 0.0
    for dataset, (dices, ious) in zip(TEST_SETS, recorder.finished):
        folder = root / 'TestDataset' / dataset
        names = [Path(p).name for p in TestDataset(str(folder / 'images'), str(folder / 'masks'), 352).images]
        if len(names) != len(dices):
            raise ValueError(f'{run}: {len(dices)} scores for {len(names)} images of {dataset}')
        gap = max(gap, abs(np.mean(dices) - reported[dataset]['mDice']), abs(np.mean(ious) - reported[dataset]['mIoU']))
        rows += [(dataset, name, dice, iou) for name, dice, iou in zip(names, dices, ious)]
    if gap > tolerance:
        raise ValueError(f'{run}: the per-image means differ from metrics.csv by up to {gap:.5f}; nothing written')
    with (out / 'results' / run / 'per_image.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('dataset', 'image', 'dice', 'iou'))
        writer.writerows(rows)
    return gap


def score(out, data_root, seeds, variants, force=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for variant in variants:
        for seed in seeds:
            run = run_name(variant, seed)
            folder = Path(out) / 'results' / run
            if not (folder / 'metrics.csv').is_file() or ((folder / 'per_image.csv').is_file() and not force):
                continue
            gap = score_run(out, variant, seed, data_root, device)
            print(f'scored {run}: largest gap to metrics.csv {gap:.1e}', flush=True)


# Statistics ---------------------------------------------------------------------------------

def mean_std(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else float('nan')


def holm(p_values):
    """Holm-adjusted p-values, in the given order."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted, running = np.empty(len(p_values)), 0.0
    for rank, index in enumerate(np.argsort(p_values)):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def paired_tests(differences, rounds=10000, seed=0):
    """Macro difference, its 95% bootstrap interval and two-sided sign-flip p-value.

    ``differences`` maps each dataset to the per-image differences (variant - full) of
    the seed-averaged Dice. Images are resampled, or their signs flipped, within their
    dataset, so that each dataset keeps its weight in the macro average.
    """
    rng = np.random.default_rng(seed)
    observed = float(np.mean([d.mean() for d in differences.values()]))
    boot, flips = np.zeros(rounds), np.zeros(rounds)
    for d in differences.values():
        boot += d[rng.integers(0, len(d), (rounds, len(d)))].mean(1)
        flips += (d * rng.choice((-1.0, 1.0), (rounds, len(d)))).mean(1)
    boot, flips = boot / len(differences), flips / len(differences)
    low, high = np.percentile(boot, [2.5, 97.5])
    p = (1 + np.sum(np.abs(flips) >= abs(observed) - 1e-12)) / (rounds + 1)
    return observed, float(low), float(high), float(p)


def image_differences(runs, variant, seeds):
    """Seeds where both runs were scored, and per dataset the differences of seed-averaged Dice."""
    common = [s for s in seeds if (runs.get((variant, s)) or {}).get('per_image')
              and (runs.get(('full', s)) or {}).get('per_image')]
    if not common:
        return [], None
    keys = sorted(runs['full', common[0]]['per_image'])
    for key in [('full', s) for s in common] + [(variant, s) for s in common]:
        if sorted(runs[key]['per_image']) != keys:
            raise ValueError(f'{runs[key]["run"]} was scored on other images than {runs["full", common[0]]["run"]}')
    differences = {}
    for dataset in TEST_SETS:
        images = [k for k in keys if k[0] == dataset]
        dice = {v: np.mean([[runs[v, s]['per_image'][k][0] for k in images] for s in common], 0)
                for v in (variant, 'full')}
        differences[dataset] = dice[variant] - dice['full']
    return common, differences


def seed_scores(entry):
    dice = {d: entry['metrics'][d]['mDice'] for d in TEST_SETS}
    return dict(dice, Mean=np.mean(list(dice.values())), Seen=np.mean([dice[d] for d in SEEN]),
                Unseen=np.mean([dice[d] for d in TEST_SETS if d not in SEEN]),
                mIoU=np.mean([entry['metrics'][d]['mIoU'] for d in TEST_SETS]), Val=entry['validation'][0])


COLUMNS = (*TEST_SETS, 'Mean', 'Seen', 'Unseen', 'mIoU', 'Val')


def summarise(runs, variants, seeds, rounds=10000):
    rows = []
    for variant in variants:
        have = [s for s in seeds if (variant, s) in runs]
        if not have:
            continue
        scores = [seed_scores(runs[variant, s]) for s in have]
        row = dict(variant=variant, label=LABELS[variant], seeds=' '.join(map(str, have)), n=len(have))
        for column in COLUMNS:
            row[column], row[f'{column} sd'] = mean_std([s[column] for s in scores])
        paired = [s for s in have if ('full', s) in runs]
        if variant != 'full' and paired:
            delta = [seed_scores(runs[variant, s])['Mean'] - seed_scores(runs['full', s])['Mean'] for s in paired]
            row['dMean'], row['dMean sd'] = mean_std(delta)
            row['worse seeds'] = f'{sum(d < 0 for d in delta)}/{len(delta)}'
            common, differences = image_differences(runs, variant, seeds)
            if differences:
                row['tested seeds'] = ' '.join(map(str, common))
                row['dImage'], row['CI low'], row['CI high'], row['p'] = paired_tests(differences, rounds)
                for dataset, d in differences.items():
                    row[f'd {dataset}'] = float(d.mean())
        rows.append(row)
    tested = [row for row in rows if 'p' in row]
    for row, adjusted in zip(tested, holm([row['p'] for row in tested])):
        row['p Holm'] = float(adjusted)
    return rows


def factorial_effects(runs, seeds):
    """Main effects and interactions of RR-Conv, ACI and FoV-Std on the macro mDice.

    An effect is the mean over the four cells at level 1 minus the mean over the four at
    level 0 of the +-1 contrast; it is computed per seed and then averaged.
    """
    common = [s for s in seeds if all((cell, s) in runs for cell in FACTORIAL)]
    if not common:
        return []
    names = ('RR-Conv', 'ACI', 'FoV-Std')
    rows = []
    for factors in [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]:
        values = []
        for seed in common:
            total = 0.0
            for cell, levels in FACTORIAL.items():
                sign = np.prod([1 if levels[f] else -1 for f in factors])
                total += sign * seed_scores(runs[cell, seed])['Mean']
            values.append(total / 4)
        mean, sd = mean_std(values)
        rows.append(dict(effect=' x '.join(names[f] for f in factors), mean=mean, sd=sd,
                         seeds=' '.join(map(str, common))))
    return rows


def complexity(variant):
    """(parameters, GMACs at 352 x 352 counted by THOP like the baselines' tables)."""
    model = get_model(model_name(variant)).eval()
    parameters = sum(p.numel() for p in model.parameters())
    try:
        import thop
    except ImportError:
        return parameters, float('nan')
    ops = model.profiling_custom_ops() if hasattr(model, 'profiling_custom_ops') else {}
    macs, _ = thop.profile(model, inputs=(torch.randn(1, 3, 352, 352),), custom_ops=ops, verbose=False)
    return parameters, macs / 1e9


# Writing the report -------------------------------------------------------------------------

def signed(value, digits=3):
    return f'{value:+.{digits}f}'.replace('+0.', '+.').replace('-0.', '-.')


def cell(row, column, digits=3):
    mean, sd = row.get(column, float('nan')), row.get(f'{column} sd', float('nan'))
    if math.isnan(mean):
        return '--'
    text = f'{mean:.{digits}f}'.lstrip('0') if mean >= 0 else f'-{-mean:.{digits}f}'.replace('-0', '-')
    return text if math.isnan(sd) else f'{text}$\\pm${sd:.{digits}f}'.replace('$0.', '$.')


def latex_table(rows, sizes):
    by_variant = {row['variant']: row for row in rows}
    lines = [r'\begin{table*}[t]', r'\centering',
             r'\caption{Ablation of PolypZero. mDice on the five test sets, mean$\pm$std over the seeds '
             r'shown in $n$. Every run uses the recipe and split of the baselines, and no number here was '
             r'used to choose anything. $\Delta$: macro mDice minus that of the full model, averaged over the '
             r'paired seeds; $^{\dagger}$: Holm-corrected sign-flip test over test images, $p<0.05$.}',
             r'\label{tab:ablation}', r'\resizebox{\linewidth}{!}{%',
             r'\begin{tabular}{lrrr' + 'c' * (len(TEST_SETS) + 1) + 'r}', r'\toprule',
             'Variant & $n$ & Params & GMACs & ' + ' & '.join(SHORT[d] for d in TEST_SETS) +
             r' & Mean & $\Delta$ \\', r'\midrule']

    def line(variant):
        row = by_variant[variant]
        params, macs = sizes[variant]
        delta = '--' if 'dMean' not in row else (signed(row['dMean'])
                                                  + (r'$^{\dagger}$' if row.get('p Holm', 1) < .05 else ''))
        return (f'{row["label"]} & {row["n"]} & {params / 1e6:.3f}M & {macs:.2f} & '
                + ' & '.join(cell(row, d) for d in TEST_SETS) + f' & {cell(row, "Mean")} & {delta} \\\\')

    if 'full' in by_variant:
        lines.append(line('full'))
    for phase, members in PHASES.items():
        present = [v for v in members if v in by_variant]
        if present:
            lines += [r'\midrule', rf'\multicolumn{{{len(TEST_SETS) + 6}}}{{l}}{{\textit{{{GROUPS[phase]}}}}} \\']
            lines += [line(v) for v in present]
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
    return '\n'.join(lines).replace('(8x params)', r'(8$\times$ params)') + '\n'


def markdown(rows, sizes, effects, problems, notes=()):
    head = ['variant', 'n', 'params', 'GMACs', *[SHORT[d] for d in TEST_SETS], 'Mean', 'Seen', 'Unseen',
            'mIoU', 'val', 'dMean (seeds)', 'worse', 'dImage [95% CI]', 'p Holm']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for row in rows:
        params, macs = sizes[row['variant']]
        values = [row['variant'], str(row['n']), f'{params:,}', f'{macs:.2f}',
                  *[cell(row, c, 4).replace('$\\pm$', ' ± ') for c in (*TEST_SETS, 'Mean', 'Seen', 'Unseen', 'mIoU', 'Val')]]
        values.append(cell({'x': row['dMean'], 'x sd': row['dMean sd']}, 'x', 4).replace('$\\pm$', ' ± ')
                      if 'dMean' in row else '')
        values.append(row.get('worse seeds', ''))
        values.append(f'{row["dImage"]:+.4f} [{row["CI low"]:+.4f}, {row["CI high"]:+.4f}]' if 'dImage' in row else '')
        values.append(f'{row["p Holm"]:.4f}' if 'p Holm' in row else '')
        lines.append('| ' + ' | '.join(values) + ' |')
    text = '\n'.join(lines) + '\n'
    if effects:
        text += '\n| effect (2x2x2, macro mDice) | mean ± sd over seeds |\n|---|---|\n'
        text += ''.join(f'| {e["effect"]} | {e["mean"]:+.4f} ± {e["sd"]:.4f} |\n' for e in effects)
    text += '\n' + ('\n'.join(f'- problem: {p}' for p in problems) if problems else
                     '- no problem found: same model, seed, recipe, split and 100 epochs in every run')
    text += ''.join(f'\n- note: {n}' for n in notes)
    return text + '\n'


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(out, seeds, variants, rounds=10000):
    out = Path(out)
    runs = collect(out, seeds, ['full', *variants])
    if not runs:
        raise SystemExit(f'No finished run under {out / "results"}')
    present = [v for v in ['full', *variants] if any((v, s) in runs for s in seeds)]
    rows = summarise(runs, present, seeds, rounds)
    effects = factorial_effects(runs, seeds)
    problems, notes = audit(runs)
    sizes = {v: complexity(v) for v in present}
    folder = out / 'polypzero_ablation'
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / 'summary.csv', [dict(row, params=sizes[row['variant']][0], gmacs=sizes[row['variant']][1])
                                       for row in rows])
    write_csv(folder / 'runs.csv', [dict(variant=v, seed=s, run=e['run'], val_epoch=e['validation'][1],
                                         epochs=e['validation'][2], **seed_scores(e))
                                    for (v, s), e in sorted(runs.items())])
    if effects:
        write_csv(folder / 'factorial.csv', effects)
    (folder / 'table.tex').write_text(latex_table(rows, sizes), encoding='utf-8')
    text = markdown(rows, sizes, effects, problems, notes)
    (folder / 'summary.md').write_text(text, encoding='utf-8')
    print(text)
    print(f'Written to {folder}')
    return rows, effects, problems


# Mechanisms ---------------------------------------------------------------------------------

def lr_squared_steps(epoch, lr=1e-4, decay_epoch=50, decay_rate=.1):
    """Sum of lr^2 over the updates of epochs 1..epoch under train.py's step schedule."""
    return STEPS_PER_EPOCH * sum((lr * decay_rate ** (e // decay_epoch)) ** 2 for e in range(1, epoch + 1))


def motion(out, seeds, variants):
    """Cosine between initial and trained kernels, beside 1 / sqrt(1 + lr^2 T / sigma^2)."""
    import train

    rows = []
    for variant in variants:
        for seed in seeds:
            path = Path(out) / 'snapshots' / run_name(variant, seed) / 'best.pth'
            if not path.is_file():
                continue
            train.set_seed(seed)
            model = get_model(model_name(variant))    # the run's initial weights: train.py builds the model first
            saved = torch.load(path, map_location='cpu', weights_only=False)
            budget = lr_squared_steps(saved['epoch'])
            sizes, formula, cosine, deviation = [], [], [], []
            for key, start, _ in named_kernels(model):
                if start.numel() < 256:
                    continue
                start, end = start.detach().flatten().double(), saved['state_dict'][key].flatten().double().cpu()
                sizes.append(start.numel())
                deviation.append(start.square().mean().sqrt().item())
                formula.append((1 + budget / deviation[-1] ** 2) ** -.5)
                cosine.append(F.cosine_similarity(start, end, dim=0).item())
            rows.append(dict(variant=variant, seed=seed, epoch=saved['epoch'], layers=len(sizes),
                             init_std=float(np.average(deviation, weights=sizes)),
                             formula=float(np.average(formula, weights=sizes)),
                             cosine=float(np.average(cosine, weights=sizes))))
            print(f'{variant:12s} seed {seed:5d} epoch {saved["epoch"]:3d}: {len(sizes):3d} kernels, '
                  f'initial std {rows[-1]["init_std"]:.4f}, cosine to start {rows[-1]["cosine"]:.3f} '
                  f'(formula {rows[-1]["formula"]:.3f})', flush=True)
    if rows:
        folder = Path(out) / 'polypzero_ablation'
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder / 'motion.csv', rows)
    return rows


def rotate(x, degrees):
    """Turn a batch about its centre by any angle; bilinear, black outside."""
    a = math.radians(degrees)
    theta = torch.tensor([[math.cos(a), -math.sin(a), 0.], [math.sin(a), math.cos(a), 0.]], dtype=x.dtype)
    grid = F.affine_grid(theta.expand(len(x), 2, 3), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)


def frame(x, width):
    x = x.clone()
    x[..., :width, :] = x[..., -width:, :] = 0
    x[..., :, :width] = x[..., :, -width:] = 0
    return x


def views(out, data_root, seeds, variants):
    """Agreement of each run's prediction with itself on transformed validation images."""
    from experiments.polypzero_analysis import score as dice, turn
    from utils.dataloader import PolypDataset

    mean, std = (torch.tensor(v)[None, :, None, None] for v in ([.485, .456, .406], [.229, .224, .225]))
    folder = data_folder(data_root, 'TrainDataset') / 'TrainDataset'
    data = PolypDataset(str(folder / 'images'), str(folder / 'masks'), 352, is_train=False)
    held = np.random.default_rng(42).permutation(len(data))[:max(1, round(len(data) * .1))]   # train.py's split
    images, masks = (torch.stack(v) for v in zip(*(data[i] for i in held)))
    images, masks = images * std + mean, masks[:, 0]
    size = images.shape[-1]
    centre = (torch.arange(size) + .5 - size / 2) ** 2
    disc = ((centre[:, None] + centre[None]) <= (size / 2 - 2) ** 2).float()
    everywhere = torch.ones(size, size)

    def inside(width):
        region = torch.zeros(size, size)
        region[width:-width, width:-width] = 1
        return region

    same = lambda p: p   # noqa: E731
    changes = {
        'turn 90/180/270': [(lambda x, k=k: turn(x, k), lambda p, k=k: turn(p, k, True), everywhere) for k in (1, 2, 3)],
        'flip (4)': [(lambda x, k=k: turn(x, k), lambda p, k=k: turn(p, k, True), everywhere) for k in (4, 5, 6, 7)],
        'turn 15/30/45': [(lambda x, a=a: rotate(x, a), lambda p, a=a: rotate(p, -a), disc) for a in (15, 30, 45)],
        'recolour (2)': [(lambda x, g=g: (x * torch.tensor(g)[None, :, None, None]).clamp(0, 1), same, everywhere)
                         for g in ((.9, .8, .75), (1.05, 1.15, 1.2))],
        'black frame 24/48': [(lambda x, w=w: frame(x, w), same, inside(w)) for w in (24, 48)],
    }
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = []
    for variant in variants:
        for seed in seeds:
            path = Path(out) / 'snapshots' / run_name(variant, seed) / 'best.pth'
            if not path.is_file():
                continue
            model = get_model(model_name(variant))
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['state_dict'])
            model.to(device).eval()

            @torch.no_grad()
            def predict(x):
                parts = []
                for k in range(0, len(x), 5):
                    output = model(((x[k:k + 5] - mean) / std).to(device))
                    output = output[-1] if isinstance(output, (tuple, list)) else output
                    low, high = output.amin((2, 3), True), output.amax((2, 3), True)   # as the evaluator: min-max, then 0.5
                    parts.append(((output - low) / (high - low + 1e-8) > .5).float().cpu())
                return torch.cat(parts)                                               # (N, 1, H, W)

            base = predict(images)[:, 0]
            row = dict(variant=variant, seed=seed, val_dice=dice(base, masks))
            for label, transforms in changes.items():
                agreement, accuracy = [], []
                for forward, back, region in transforms:
                    seen = (back(predict(forward(images))) > .5).float()[:, 0]
                    agreement.append(dice(seen * region, base * region))
                    accuracy.append(dice(seen * region, masks * region))
                row[f'{label} agreement'], row[f'{label} dice'] = float(np.mean(agreement)), float(np.mean(accuracy))
            rows.append(row)
            print(f'{variant:12s} seed {seed:5d}: val Dice {row["val_dice"]:.4f} | '
                  + ' | '.join(f'{label} {row[f"{label} agreement"]:.3f}' for label in changes), flush=True)
    if rows:
        folder = Path(out) / 'polypzero_ablation'
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder / 'views.csv', rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['adopt', 'status', 'train', 'score', 'report', 'motion', 'views'])
    parser.add_argument('--output_root', required=True)
    parser.add_argument('--data_root', default='./data')
    parser.add_argument('--phases', nargs='+', choices=sorted(PHASES),
                        help='A B C D; required by train, all by default for the other commands')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, help='only these variants (default: all)')
    parser.add_argument('--dry_run', action='store_true', help='train: print the commands only')
    parser.add_argument('--force', action='store_true', help='score: score runs again')
    parser.add_argument('--rounds', type=int, default=10000, help='report: bootstrap and sign-flip rounds')
    parser.add_argument('--checkpoint', help='adopt: best.pth of the run')
    parser.add_argument('--notebook', help='adopt: the Colab notebook that trained it, with its output')
    parser.add_argument('--folder', help='adopt: a folder of X.pth files, each beside its X.ipynb')
    args = parser.parse_args(argv)
    if args.command == 'train' and not args.phases:
        parser.error('train needs --phases, e.g. --phases A')
    args.phases = args.phases or sorted(PHASES)
    chosen = [v for phase in args.phases for v in PHASES[phase] if not args.variants or v in args.variants]
    if args.command == 'adopt':
        if args.folder:
            adopt_folder(args.output_root, args.folder)
        elif args.checkpoint and args.notebook:
            adopt(args.output_root, args.checkpoint, args.notebook)
        else:
            parser.error('adopt needs --folder, or --checkpoint with --notebook')
    elif args.command == 'status':
        status(args.output_root, args.seeds)
    elif args.command == 'train':
        train(args.output_root, args.phases, args.seeds, args.variants, args.dry_run)
    elif args.command == 'score':
        score(args.output_root, args.data_root, args.seeds, ['full', *chosen], args.force)
    elif args.command == 'report':
        report(args.output_root, args.seeds, chosen, args.rounds)
    elif args.command == 'motion':
        motion(args.output_root, args.seeds, ['full', *chosen])
    else:
        views(args.output_root, args.data_root, args.seeds, ['full', *chosen])


if __name__ == '__main__':
    main()
