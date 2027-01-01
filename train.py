import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from torch.utils.data import DataLoader, RandomSampler, Subset

from loss import get_loss, list_losses
from models import get_model, list_models
from utils.checkpoint import Checkpointer
from utils.dataloader import PolypDataset
from utils.evaluator import Evaluator
from utils.logger import Logger
from utils.run_paths import check_run_destination, output_directories
from utils.setup_dataset import setup_dataset
from utils.trainer import Trainer

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

def build_optimizer(args, model):
    return torch.optim.Adam(model.parameters(), lr=args.lr), "Adam"

def read_split(path, names):
    with open(path, encoding='utf-8') as handle:
        rows = {row['image']: row for row in csv.DictReader(handle)}
    missing = sorted(set(names) - set(rows))
    unknown = sorted(set(rows) - set(names))
    if missing or unknown:
        raise ValueError(f'{path} does not match the development images: '
                         f'{len(missing)} images without a subset, {len(unknown)} listed images not found')
    bad = sorted({row['subset'] for row in rows.values()} - {'train', 'validation'})
    if bad:
        raise ValueError(f'Unknown subsets in {path}: {bad}')
    return rows

def nested_subset(train_ids, names, rows, fraction, seed):
    rng = np.random.default_rng(seed)
    keep = []
    for source in sorted({rows[names[i]]['source'] for i in train_ids}):
        ids = [i for i in train_ids if rows[names[i]]['source'] == source]
        groups = sorted({rows[names[i]]['group'] for i in ids})
        size = {g: sum(rows[names[i]]['group'] == g for i in ids) for g in groups}
        chosen, count = set(), 0
        for g in rng.permutation(len(groups)):
            if count >= fraction * len(ids):
                break
            chosen.add(groups[g])
            count += size[groups[g]]
        keep += [i for i in ids if rows[names[i]]['group'] in chosen]
    return sorted(keep)

def file_sha256(path):
    with open(path, 'rb') as handle:
        return hashlib.sha256(handle.read()).hexdigest()

def drop_logged_epochs(csv_path, first_epoch):
    """Remove the log rows of the epochs that are trained again after a resume."""
    if not os.path.exists(csv_path):
        return
    with open(csv_path, newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        fieldnames, rows = reader.fieldnames, list(reader)
    keep = [row for row in rows if int(row['epoch']) < first_epoch]
    if len(keep) < len(rows):
        with open(csv_path, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(keep)
        print(f"[Resume] Removed {len(rows) - len(keep)} log rows from epoch {first_epoch} on.")

def backup_run(backup_dir, checkpointer, logger):
    """Copy the log, the best weights without optimizer state and the last checkpoint to backup_dir."""
    os.makedirs(backup_dir, exist_ok=True)

    def put(name, write):
        temporary = os.path.join(backup_dir, name + '.tmp')
        write(temporary)
        os.replace(temporary, os.path.join(backup_dir, name))

    best = torch.load(checkpointer.get_best_path(), map_location='cpu', weights_only=False)
    weights = {key: best[key] for key in ('epoch', 'model_name', 'model_architecture', 'state_dict', 'metrics')
               if key in best}
    put('train_log.csv', lambda path: shutil.copyfile(logger.csv_path, path))
    put('best.pth', lambda path: torch.save(weights, path))
    put('last.pth', lambda path: shutil.copyfile(os.path.join(checkpointer.save_dir, 'last.pth'), path))

def train_single_run(args) -> dict:
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tag = args.run_name or args.model
    log_root, snapshot_root, result_root = output_directories(args.output_root)
    check_run_destination(log_root, snapshot_root, tag, args.resume)

    print("\n============================================================")
    print("POLYP SEGMENTATION TRAINING PIPELINE")
    print("============================================================")
    print(f"Model: {args.model} | Loss: {args.loss} | Seed: {args.seed} | Device: {device}")
    print(f"Resolution: {args.trainsize}x{args.trainsize} (random scale per batch from [0.75, 1.0, 1.25])")
    print(f"LR: {args.lr} | Epochs: {args.epochs} | Batch: {args.batchsize}")
    print(f"Output Tag: {tag}")
    print(f"Output Root: {log_root.parent}")
    print("============================================================")

    data_root = setup_dataset(args.data_root)
    train_img_dir = os.path.join(data_root, 'TrainDataset', 'images')
    train_gt_dir = os.path.join(data_root, 'TrainDataset', 'masks')

    num_workers = min(4, os.cpu_count() or 1)
    train_ds = PolypDataset(train_img_dir, train_gt_dir, args.trainsize, is_train=True, cache=args.cache_images)
    count = len(train_ds)
    if count < 2:
        raise ValueError("At least two training pairs are required")
    names = [os.path.basename(path) for path in train_ds.images]
    if args.split:
        rows = read_split(args.split, names)
        train_ids = [i for i, n in enumerate(names) if rows[n]['subset'] == 'train']
        val_ids = [i for i, n in enumerate(names) if rows[n]['subset'] == 'validation']
    else:
        indices = np.random.default_rng(42).permutation(count).tolist()
        nval = max(1, round(count * .1))
        val_ids, train_ids = indices[:nval], indices[nval:]
    steps = args.steps_per_epoch or len(train_ids) // args.batchsize
    if args.fraction < 1:
        if not args.split:
            raise ValueError('--fraction needs --split with group and source columns')
        subset_seed = args.seed if args.subset_seed is None else args.subset_seed
        train_ids = nested_subset(train_ids, names, rows, args.fraction, subset_seed)
    val_ds = PolypDataset(train_img_dir, train_gt_dir, args.trainsize, is_train=False)
    val_ds.cache = train_ds.cache
    if args.no_rot90:
        train_ds.aug.rotate_prob = 0.0
    print(f"[Data] Copy-paste probability: {train_ds.aug.copypaste_prob} | "
          f"quarter-turn probability: {train_ds.aug.rotate_prob}")
    if args.fraction < 1 or args.steps_per_epoch:
        sampler = RandomSampler(Subset(train_ds, train_ids), num_samples=steps * args.batchsize)
        train_loader = DataLoader(Subset(train_ds, train_ids), batch_size=args.batchsize, sampler=sampler,
                                  num_workers=num_workers, pin_memory=True, drop_last=True)
    else:
        train_loader = DataLoader(Subset(train_ds, train_ids), batch_size=args.batchsize,
                                  shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(Subset(val_ds, val_ids), batch_size=args.batchsize,
                            shuffle=False, num_workers=num_workers)
    with open(log_root / f'{tag}_config.json', 'w', encoding='utf-8') as handle:
        json.dump({'config': vars(args), 'split_sha256': file_sha256(args.split) if args.split else None,
                   'steps_per_epoch': len(train_loader),
                   'train': [train_ds.images[i] for i in train_ids],
                   'validation': [val_ds.images[i] for i in val_ids]}, handle, indent=2)
    print(f"[Data] Training pairs: {len(train_ids)} | Validation pairs: {len(val_ids)} | "
          f"steps per epoch: {len(train_loader)}")

    print(f"[Init] Initializing model '{args.model}'...")
    if args.no_pretrained:
        import models.pranet as pranet
        backbone = pranet.res2net50_v1b_26w_4s
        pranet.res2net50_v1b_26w_4s = lambda pretrained=False, **kwargs: backbone(pretrained=False, **kwargs)
    model = get_model(args.model)
    loss_fn = get_loss(args.loss)

    optimizer, opt_name = build_optimizer(args, model)

    logger = Logger(log_dir=log_root, model_name=tag)
    checkpointer = Checkpointer(save_dir=snapshot_root, model_name=tag, save_periodic=not args.no_periodic)
    val_evaluator = Evaluator(data_root=data_root, model=model, device=device, testsize=args.trainsize)
    trainer = Trainer(model, optimizer, loss_fn, args, logger, checkpointer)

    start_epoch = 1
    if args.resume:
        resumed_epoch, resumed_metrics = Checkpointer.load(
            model, args.resume, device=device, optimizer=optimizer, trainer=trainer
        )
        start_epoch = resumed_epoch + 1
        checkpointer.restore_best(args.resume, resumed_epoch, resumed_metrics, model=model)
        drop_logged_epochs(logger.csv_path, start_epoch)
        print(f"[Resume] Resumed from epoch {resumed_epoch} "
              f"(best mDice so far: {checkpointer.best_dice:.4f}). "
              f"Continuing from epoch {start_epoch}.")

    print(f"[Init] Optimizer: {opt_name} | lr={args.lr}")
    print(f"\n[Train] Starting training from epoch {start_epoch} to {args.epochs}...")

    last_backup, copied = time.monotonic(), start_epoch - 1
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.monotonic()
        train_stats = trainer.train_one_epoch(train_loader, epoch)
        val_metrics = trainer.validate(val_loader, val_evaluator)
        logger.log(epoch, train_stats, val_metrics)
        checkpointer.save(model, optimizer, epoch, val_metrics,
                          training_state=trainer.training_state_dict())
        print(f"[Time] Epoch {epoch}: {time.monotonic() - started:.1f} s (training, validation and checkpoint)")
        if args.backup_dir and time.monotonic() - last_backup >= args.backup_minutes * 60:
            backup_run(args.backup_dir, checkpointer, logger)
            last_backup, copied = time.monotonic(), epoch
            print(f"[Backup] Copied the state of epoch {epoch} to '{args.backup_dir}'.")
    if args.backup_dir and copied < args.epochs:
        # a session lost during the final test then resumes at the last epoch and only repeats the test
        backup_run(args.backup_dir, checkpointer, logger)
        print(f"[Backup] Copied the state of epoch {args.epochs} to '{args.backup_dir}' before the final test.")

    logger.close()

    best_weights = checkpointer.get_best_path()
    all_results = None
    if os.path.exists(best_weights):
        print("\n============================================================")
        print(f"RUNNING FINAL BENCHMARK ON BEST MODEL: {best_weights}")
        print("============================================================")
        Checkpointer.load(model, best_weights, device=device)
        evaluator = Evaluator(
            data_root=data_root,
            model=model,
            device=device,
            testsize=args.trainsize,
            model_name=args.model,
            weights_path=best_weights
        )
        results_dir = os.path.join(result_root, tag)

        print("\n[Evaluation] Profiling efficiency...")
        efficiency = evaluator.benchmark_efficiency(measure_cpu=True)

        print("\n[Evaluation] Running benchmark across 5 datasets...")
        results = evaluator.evaluate_all(save_results_dir=results_dir, save_masks=not args.no_masks)
        evaluator.save_per_image(os.path.join(results_dir, 'per_image.csv'))

        evaluator.print_table(results, efficiency=efficiency, model_name=tag)
        evaluator.save_csv(results, path=os.path.join(results_dir, 'metrics.csv'), efficiency=efficiency)
        evaluator.save_latex(results, path=os.path.join(results_dir, 'metrics.tex'), efficiency=efficiency)
        all_results = results

    return all_results

def main():
    parser = argparse.ArgumentParser(description="Train a polyp segmentation network with the shared recipe")
    parser.add_argument('--model', type=str, default='polyporient', help=f'Model name. Available: {list_models()}')
    parser.add_argument('--loss', type=str, default='structure_loss', help=f'Loss name. Available: {list_losses()}')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batchsize', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--data_root', type=str, default='./data', help='Dataset root; downloaded on first use')
    parser.add_argument('--output_root', type=str, default='.', help='Root of logs/, snapshots/ and results/')
    parser.add_argument('--run_name', type=str, default=None, help='Name of the run folder (default: the model name)')
    parser.add_argument('--resume', type=str, default=None, help='Checkpoint of this run to continue from')
    parser.add_argument('--no_periodic', action='store_true', default=False,
                        help='Keep only the best checkpoint, without a snapshot every 10 epochs')
    parser.add_argument('--no_amp', action='store_true', default=False, help='Disable mixed precision on CUDA')
    parser.add_argument('--split', type=str, default=None,
                        help='CSV assigning every development image to train or validation '
                             '(default: the random 10%% validation split of release v1.0)')
    parser.add_argument('--fraction', type=float, default=1.0,
                        help='Share of the training groups to use, drawn per source as nested subsets')
    parser.add_argument('--subset_seed', type=int, default=None, help='Seed of the nested subsets (default: --seed)')
    parser.add_argument('--steps_per_epoch', type=int, default=None,
                        help='Optimisation steps per epoch (default: full training set / batch size)')
    parser.add_argument('--no_pretrained', action='store_true', default=False,
                        help='Train PraNet without its ImageNet backbone weights')
    parser.add_argument('--no_rot90', action='store_true', default=False,
                        help='Turn off the quarter-turn rotation of the training augmentation')
    parser.add_argument('--cache_images', action='store_true', default=False,
                        help='Keep the decoded development images in memory')
    parser.add_argument('--no_masks', action='store_true', default=False,
                        help='Do not write the predicted test masks')
    parser.add_argument('--backup_dir', type=str, default=None,
                        help='Folder that receives a copy of the log, the best weights and the last checkpoint '
                             'every --backup_minutes minutes and after the last epoch, to resume a run after a '
                             'lost session')
    parser.add_argument('--backup_minutes', type=float, default=30.0, help='Minutes between two copies')
    args = parser.parse_args()
    args.amp = not args.no_amp

    if args.run_name and (args.run_name in {'.', '..'} or any(c in args.run_name for c in '/\\')):
        parser.error('--run_name must be a directory name, not a path')
    if args.no_pretrained and args.model != 'pranet':
        parser.error('--no_pretrained only applies to pranet')
    if not 0 < args.fraction <= 1:
        parser.error('--fraction must lie in (0, 1]')

    args.trainsize = 352
    args.clip = 0.5
    args.decay_rate = 0.1
    args.decay_epoch = 50
    train_single_run(args)

if __name__ == '__main__':
    main()
