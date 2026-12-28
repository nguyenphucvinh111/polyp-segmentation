import argparse
import json
import os
import random
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from torch.utils.data import DataLoader, Subset

from loss import get_loss, list_losses
from models import get_model, list_models
from utils.checkpoint import Checkpointer
from utils.dataloader import PolypDataset, get_loader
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
    train_loader = get_loader(
        train_img_dir, train_gt_dir,
        batchsize=args.batchsize,
        trainsize=args.trainsize,
        shuffle=True,
        num_workers=num_workers,
        is_train=True
    )
    count = len(train_loader.dataset)
    if count < 2:
        raise ValueError("At least two training pairs are required")
    indices = np.random.default_rng(42).permutation(count).tolist()
    nval = max(1, round(count * .1))
    val_ids, train_ids = indices[:nval], indices[nval:]
    train_ds = train_loader.dataset
    val_ds = PolypDataset(train_img_dir, train_gt_dir, args.trainsize, is_train=False)
    print(f"[Data] Copy-paste probability: {train_ds.aug.copypaste_prob}")
    train_loader = DataLoader(Subset(train_ds, train_ids), batch_size=args.batchsize,
                              shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(Subset(val_ds, val_ids), batch_size=args.batchsize,
                            shuffle=False, num_workers=num_workers)
    with open(log_root / f'{tag}_config.json', 'w', encoding='utf-8') as handle:
        json.dump({'config': vars(args), 'train': [train_ds.images[i] for i in train_ids],
                   'validation': [val_ds.images[i] for i in val_ids]}, handle, indent=2)
    print(f"[Data] Training pairs: {len(train_loader.dataset)} | Validation pairs: {len(val_loader.dataset)}")

    print(f"[Init] Initializing model '{args.model}'...")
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
        print(f"[Resume] Resumed from epoch {resumed_epoch} "
              f"(best mDice so far: {checkpointer.best_dice:.4f}). "
              f"Continuing from epoch {start_epoch}.")

    print(f"[Init] Optimizer: {opt_name} | lr={args.lr}")
    print(f"\n[Train] Starting training from epoch {start_epoch} to {args.epochs}...")

    for epoch in range(start_epoch, args.epochs + 1):
        train_stats = trainer.train_one_epoch(train_loader, epoch)
        val_metrics = trainer.validate(val_loader, val_evaluator)
        logger.log(epoch, train_stats, val_metrics)
        checkpointer.save(model, optimizer, epoch, val_metrics,
                          training_state=trainer.training_state_dict())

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
        results = evaluator.evaluate_all(save_results_dir=results_dir)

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
    args = parser.parse_args()
    args.amp = not args.no_amp

    if args.run_name and (args.run_name in {'.', '..'} or any(c in args.run_name for c in '/\\')):
        parser.error('--run_name must be a directory name, not a path')

    args.trainsize = 352
    args.clip = 0.5
    args.decay_rate = 0.1
    args.decay_epoch = 50
    train_single_run(args)

if __name__ == '__main__':
    main()
