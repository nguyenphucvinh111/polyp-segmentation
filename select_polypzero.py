"""Choose one PolypZero candidate before the long runs.  Test sets are never opened.

Every candidate is trained for the full schedule with the Trainer, loss, optimizer,
split and augmentation of train.py.  The candidates only share each batch, so images
are decoded once and all of them see the same data.  Two tasks:

    val    train on the usual 1305 images, score the usual 145 validation images
    cross  train on the 900 Kvasir images, score the 550 ClinicDB images of
           TrainDataset, i.e. a hospital the network has never seen

The rule is fixed in advance: a candidate's score is the mean of both Dice values,
each averaged over the last ten epochs.  The kernel type with the best mean score
wins; image normalisation is kept only if it helps on average over all types.

    python select_polypzero.py --out /content/drive/MyDrive/polyp_runs/polypzero_selection

Run the same command again after a disconnection: it continues from the last save.
"""

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torch.utils.flop_counter import FlopCounterMode

import train
import utils.trainer
from models import get_model
from utils.dataloader import PolypDataset
from utils.setup_dataset import setup_dataset
from utils.trainer import Trainer

KINDS = ('ind', 'lk', 'bank', 'c8')
ARMS = ['edanet', 'edanet_eq'] + [f'polypzero_{k}{s}' for k in KINDS for s in ('', '_in')]
# The selection was run with the first EDANet control; edanet_eq now follows the published EDANet.
BUILD = {'edanet_eq': 'edanet_eq_v1'}
TASKS = ('val', 'cross')
LAST = 10      # epochs averaged for the score
SAVE = 10      # epochs between two saves


class Quiet(list):
    """Stands in for tqdm: the Trainer is called once per batch here."""

    def __init__(self, items, **_):
        super().__init__(items)

    def set_postfix(self, *_, **__):
        pass


class SharedLoss:
    """``structure_loss`` with its boundary weight computed once per batch.

    The 31x31 pooling of the mask is the expensive part and is identical for every output
    of every candidate.  A test checks that the values equal those of loss/structure_loss.py.
    """

    def __init__(self):
        self.weights = {}

    def next_batch(self):
        self.weights.clear()

    def __call__(self, pred, mask):
        size = mask.shape[-1]
        if size not in self.weights:
            self.weights[size] = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
        weit = self.weights[size]
        wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
        wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
        pred = torch.sigmoid(pred)
        inter = ((pred * mask) * weit).sum(dim=(2, 3))
        union = ((pred + mask) * weit).sum(dim=(2, 3))
        wiou = 1 - (inter + 1) / (union - inter + 1)
        return (wbce + wiou).mean()


def recipe(model, epochs=100):
    """Default arguments of ``python train.py --model NAME`` (a test compares both)."""
    return argparse.Namespace(model=model, recipe='baseline', lr=1e-4, weight_decay=1e-4, scheduler='step',
                              warmup_epochs=5, boundary_weight=0.2, fast=False, legacy_multiscale=False, amp=True,
                              batchsize=8, epochs=epochs, trainsize=352, clip=0.5, decay_rate=0.1, decay_epoch=50)


def split(names, task):
    """Indices of the training and scoring images inside TrainDataset."""
    if task == 'val':                                   # the split of train.py
        order = np.random.default_rng(42).permutation(len(names)).tolist()
        held = max(1, round(len(names) * .1))
        return order[held:], order[:held]
    clinic = [Path(n).stem.isdigit() for n in names]    # ClinicDB files are numbered, Kvasir files carry long ids
    return [i for i, c in enumerate(clinic) if not c], [i for i, c in enumerate(clinic) if c]


def shrink(source, target, side=352):
    """Copy the training images with their shorter side limited to ``side``; loading becomes several times faster."""
    def one(job):
        path, out, method = job
        if out.exists():
            return
        with Image.open(path) as image:
            image = image.convert('RGB' if method == Image.BILINEAR else 'L')
            ratio = side / min(image.size)
            if ratio < 1:
                image = image.resize(tuple(max(side, round(v * ratio)) for v in image.size), method)
            image.save(out.with_suffix('.part'), format='PNG', compress_level=1)
        os.replace(out.with_suffix('.part'), out)
    jobs = []
    for folder, method in (('images', Image.BILINEAR), ('masks', Image.NEAREST)):
        (target / folder).mkdir(parents=True, exist_ok=True)
        jobs += [(p, target / folder / p.name, method) for p in sorted((source / folder).iterdir())]
    with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        list(pool.map(one, jobs))


@torch.no_grad()
def dice(model, images, masks):
    """Mean Dice exactly as Trainer.validate defines it: min-max normalised map, threshold 0.5."""
    model.eval()
    total = 0.
    for k in range(0, len(images), 8):
        out = model(images[k:k + 8])
        p = torch.sigmoid(out[-1] if isinstance(out, (tuple, list)) else out)[:, 0]
        low, high = p.amin((1, 2), keepdim=True), p.amax((1, 2), keepdim=True)
        p, g = ((p - low) / (high - low + 1e-8) > .5).float(), masks[k:k + 8, 0]
        total += ((2 * (p * g).sum((1, 2)) + 1e-8) / (p.sum((1, 2)) + g.sum((1, 2)) + 1e-8)).sum().item()
    return total / len(images)


class Arm:
    def __init__(self, name, seed, epochs, loss):
        train.set_seed(seed)
        self.name, self.history, args = name, [], recipe(name, epochs)
        self.model = get_model(BUILD.get(name, name))
        optimizer, _ = train.build_optimizer(args, self.model)
        self.trainer = Trainer(self.model, optimizer, loss, args, None, None)

    def state(self):
        return dict(model=self.model.state_dict(), optimizer=self.trainer.optimizer.state_dict(),
                    scaler=self.trainer.scaler.state_dict(), history=self.history)

    def restore(self, state):
        self.model.load_state_dict(state['model'])
        self.trainer.optimizer.load_state_dict(state['optimizer'])
        if state['scaler']:
            self.trainer.scaler.load_state_dict(state['scaler'])
        self.history = state['history']


def run(task, arms, data_root, out, epochs=100, seed=42, workers=None, stop_after=None):
    """Train all arms on one task and return {arm: history}; continues an interrupted run."""
    utils.trainer.tqdm = Quiet
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source, small = Path(data_root) / 'TrainDataset', Path(data_root) / 'TrainDataset_352'
    shrink(source, small)
    data = PolypDataset(str(small / 'images'), str(small / 'masks'), 352, is_train=True)
    full = PolypDataset(str(source / 'images'), str(source / 'masks'), 352, is_train=False)
    names = [os.path.basename(p) for p in full.images]
    assert names == [os.path.basename(p) for p in data.images]
    train_ids, score_ids = split(names, task)
    workers = min(4, os.cpu_count() or 1) if workers is None else workers
    scored = list(DataLoader(Subset(full, score_ids), batch_size=50, num_workers=workers))
    images, masks = (torch.cat([b[i] for b in scored]).to(device) for i in (0, 1))

    shared = SharedLoss()
    team, start, store = [Arm(n, seed, epochs, shared) for n in arms], 1, Path(out) / f'{task}.pt'
    setup = dict(task=task, arms=list(arms), epochs=epochs, seed=seed, train=len(train_ids), scored=len(score_ids))
    if store.exists():
        saved = torch.load(store, map_location='cpu')
        if saved['setup'] != setup:
            raise ValueError(f'{store} belongs to another selection: {saved["setup"]}')
        for arm in team:
            arm.restore(saved['states'][arm.name])
        start = saved['epoch'] + 1
    if start <= epochs:
        print(f'\n[{task}] {len(arms)} candidates | {len(train_ids)} training images | {len(score_ids)} scored images | '
              f'epochs {start}-{epochs} | {torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"}', flush=True)
    clock = []
    for epoch in range(start, epochs + 1):
        began = time.time()
        train.set_seed(seed * 1000 + epoch)     # every epoch is reproducible on its own, also after a restart
        loader = DataLoader(Subset(data, train_ids), batch_size=8, shuffle=True, num_workers=workers,
                            pin_memory=device.type == 'cuda', drop_last=True)
        loss = dict.fromkeys(arms, 0.)
        for x, y in loader:
            batch, state = [(x.to(device, non_blocking=True), y.to(device, non_blocking=True))], random.getstate()
            shared.next_batch()
            for arm in team:
                random.setstate(state)          # same random image scale for every candidate
                stats = arm.trainer.train_one_epoch(batch, epoch)
                loss[arm.name] += (stats['loss2'] or stats['loss']) / len(loader)       # loss of the final output
        often = epoch > epochs // 2 if task == 'val' else epoch > epochs - LAST
        for arm in team:
            value = dice(arm.model, images, masks) if often or epoch % 10 == 0 else None
            arm.history.append(dict(epoch=epoch, loss=loss[arm.name], dice=value))
        if epoch % SAVE == 0 or epoch == epochs:
            store.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(setup=setup, epoch=epoch, states={a.name: a.state() for a in team}), f'{store}.tmp')
            os.replace(f'{store}.tmp', store)
        clock.append(time.time() - began)
        left = (epochs - epoch) * np.mean(clock[-5:]) / 60
        shown = '  '.join(f'{a.name.replace("polypzero_", "")} {a.history[-1]["dice"]:.3f}' for a in team
                          if a.history[-1]['dice'] is not None)
        print(f'[{task}] epoch {epoch:3d}/{epochs} | {clock[-1]:4.0f} s | {left:4.0f} min left | {shown}', flush=True)
        if stop_after and epoch >= stop_after:
            break
    return {a.name: a.history for a in team}


def summarise(histories):
    """One row per candidate: best epoch value and mean of the last epochs of each task."""
    rows = {}
    for task, arms in histories.items():
        for name, history in arms.items():
            values = [(h['dice'], h['epoch']) for h in history if h['dice'] is not None]
            row = rows.setdefault(name, {})
            row[task], row[f'{task}_loss'] = float(np.mean([v for v, _ in values[-LAST:]])), history[-1]['loss']
            if task == 'val':
                row['best'], row['best_epoch'] = max(values, key=lambda v: v[0])
    for row in rows.values():
        row['score'] = float(np.mean([row[t] for t in histories]))
    return rows


def decide(rows):
    """Winner by main effects: ten noisy numbers are never compared one by one."""
    def score(kind, suffix):
        return rows[f'polypzero_{kind}{suffix}']['score']
    kinds = {k: (score(k, '') + score(k, '_in')) / 2 for k in KINDS}
    gain = float(np.mean([score(k, '_in') - score(k, '') for k in KINDS]))
    best = max(kinds, key=kinds.get)
    return dict(kinds=kinds, input_norm_gain=gain, winner=f'polypzero_{best}' + ('_in' if gain > 0 else ''))


def report(rows, choice, device_name):
    print(f'\n===== COPY FROM HERE ===== ({device_name})')
    print(f'{"candidate":20s} {"params":>8s} {"GMAC":>5s} | {"best val":>8s} {"(ep)":>5s} | {"val":>6s} {"cross":>6s} '
          f'{"score":>6s} | {"loss val":>8s} {"loss crs":>8s}')
    for name, r in sorted(rows.items(), key=lambda item: -item[1]['score']):
        model = get_model(BUILD.get(name, name)).eval()
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(torch.zeros(1, 3, 352, 352))
        print(f'{name:20s} {sum(p.numel() for p in model.parameters()):8,d} {counter.get_total_flops() / 2e9:5.2f} | '
              f'{r["best"]:8.4f} {r["best_epoch"]:5d} | {r["val"]:6.4f} {r["cross"]:6.4f} {r["score"]:6.4f} | '
              f'{r["val_loss"]:8.3f} {r["cross_loss"]:8.3f}')
    print('kernel types: ' + '  '.join(f'{k} {v:.4f}' for k, v in sorted(choice['kinds'].items(), key=lambda i: -i[1])))
    print(f'image normalisation: {choice["input_norm_gain"]:+.4f} on average')
    print(f'WINNER: {choice["winner"]}')
    print('===== TO HERE =====')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True, help='folder for saves and results (use Google Drive on Colab)')
    parser.add_argument('--data_root', default='./data')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    out = Path(args.out)
    if args.out.startswith('/content/drive') and not Path('/content/drive/MyDrive').is_dir():
        parser.error('mount Google Drive first')
    out.mkdir(parents=True, exist_ok=True)
    root = setup_dataset(args.data_root)
    histories = {task: run(task, ARMS, root, out, seed=args.seed) for task in TASKS}
    rows = summarise(histories)
    choice = decide(rows)
    (out / 'result.json').write_text(json.dumps(dict(rows=rows, choice=choice, histories=histories), indent=1))
    report(rows, choice, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')


if __name__ == '__main__':
    main()
