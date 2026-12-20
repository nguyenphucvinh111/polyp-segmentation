"""
End-to-End Training Entry Point for Polyp Segmentation.

Usage:
    # Single seed:
    python train.py --model pid_unet --loss structure_loss --seed 42
    python train.py --model pranet --loss structure_loss --seed 42

    # Multi-seed or seeds list:
    python train.py --model pid_unet --seeds 42 --multiseed
    python train.py --model pid_unet --seeds 42 3407 1234 --multiseed

    # Earlier PID-UNet recipe (AdamW 3e-4, warm-up + cosine, no copy-paste):
    python train.py --model pid_unet --recipe pid --seed 42

Every model uses the baseline recipe below unless --recipe pid is given.
Boundary supervision belongs to the PID architectures and is kept in both recipes.

Baseline recipe:
    Epochs: 100  (PraNet paper: 20; Polyp-PVT Table II: 100; we default 100)
    Initial Learning Rate: 1e-4
    Optimizer: Adam for PraNet/SANet/HarDNet-MSEG/UNet variants
               AdamW (weight_decay=args.weight_decay) for Polyp-PVT  [Table II]
    Batch Size: 16
    Input Resolution: 352x352 (with multi-scale [0.75, 1.0, 1.25] per batch)
    Gradient Clipping: 0.5
    LR Decay: factor 0.1 every 50 epochs
    Deep Supervision: lateral_map_5, 4, 3, 2
"""

import argparse
import os
import sys
import warnings
import random
import numpy as np
import torch

# Suppress deprecation and future warnings (e.g. from timm)
warnings.filterwarnings("ignore")

# Avoid CUDA memory fragmentation on GPUs
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Ensure the repository root is in sys.path regardless of execution CWD
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import get_model, list_models
from models._pid_family import PID_V2_MODELS
from loss import get_loss, list_losses
from utils.setup_dataset import setup_dataset
from utils.dataloader import get_loader
from utils.trainer import Trainer
from utils.logger import Logger
from utils.checkpoint import Checkpointer
from utils.evaluator import Evaluator
from utils.run_paths import output_directories, check_run_destination


def set_seed(seed: int = 42):
    """Ensure strict experimental reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def parse_seeds(args) -> list[int]:
    """Parse single or multiple seeds from --seed, --seeds, or --multiseed."""
    if args.seeds is not None:
        raw = args.seeds
        if isinstance(raw, (int, str)):
            raw = [raw]
        seeds = []
        for item in raw:
            if isinstance(item, str):
                for part in item.replace(',', ' ').split():
                    if part.strip().isdigit():
                        seeds.append(int(part.strip()))
            elif isinstance(item, int):
                seeds.append(item)
        return seeds if seeds else [args.seed]
    elif args.multiseed:
        return [42, 3407, 1234]
    else:
        return [args.seed]


def resolve_recipe(args):
    """Fill learning rate and scheduler from the recipe; explicit flags win."""
    pid = args.recipe == 'pid'
    args.lr = args.lr if args.lr is not None else (3e-4 if pid else 1e-4)
    args.scheduler = args.scheduler or ('cosine' if pid else 'step')
    return args


def build_optimizer(args, model):
    """The recipe, not the model family, selects the optimizer (Polyp-PVT keeps its published AdamW)."""
    if getattr(args, 'recipe', 'baseline') == 'pid' or args.model.lower() == 'polyp_pvt':
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        return optimizer, f"AdamW (weight_decay={args.weight_decay})"
    return torch.optim.Adam(model.parameters(), lr=args.lr), "Adam"


def train_single_run(args, seed: int, run_name: str = None) -> dict:
    """Train a model for a specific seed."""
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = args.model
    tag = run_name if run_name else model_name
    log_root, snapshot_root, result_root = output_directories(getattr(args, 'output_root', '.'))
    check_run_destination(log_root, snapshot_root, tag, args.resume)

    print(f"\n============================================================")
    print(f"POLYP SEGMENTATION TRAINING PIPELINE")
    print(f"============================================================")
    print(f"Model: {args.model} | Loss: {args.loss} | Seed: {seed} | Device: {device}")
    ms_info = "Single-scale 352x352" if args.fast else ("Legacy 3-pass [0.75, 1.0, 1.25]" if getattr(args, 'legacy_multiscale', False) else "Stochastic Multi-scale [0.75, 1.0, 1.25] (Fast)")
    print(f"Resolution: {args.trainsize}x{args.trainsize} ({ms_info})")
    print(f"Recipe: {getattr(args, 'recipe', 'baseline')} | Scheduler: {getattr(args, 'scheduler', 'step')}")
    print(f"LR: {args.lr} | Epochs: {args.epochs} | Batch: {args.batchsize}")
    print(f"Output Tag: {tag}")
    print(f"Output Root: {log_root.parent}")
    print(f"============================================================")

    # 1. Setup Dataset
    data_root = setup_dataset(args.data_root)
    train_img_dir = os.path.join(data_root, 'TrainDataset', 'images')
    train_gt_dir = os.path.join(data_root, 'TrainDataset', 'masks')
    val_img_dir = os.path.join(data_root, 'TestDataset', 'CVC-ClinicDB', 'images')
    val_gt_dir = os.path.join(data_root, 'TestDataset', 'CVC-ClinicDB', 'masks')

    # 2. Data Loaders
    num_workers = min(4, os.cpu_count() or 1)
    train_loader = get_loader(
        train_img_dir, train_gt_dir,
        batchsize=args.batchsize,
        trainsize=args.trainsize,
        shuffle=True,
        num_workers=num_workers,
        is_train=True
    )
    # Hold out training images; never select epochs on a test dataset.
    import json
    from torch.utils.data import Subset, DataLoader
    from utils.dataloader import PolypDataset
    count = len(train_loader.dataset)
    if count < 2:
        raise ValueError("At least two training pairs are required")
    indices = np.random.default_rng(42).permutation(count).tolist()
    nval = max(1, round(count * .1))
    val_ids, train_ids = indices[:nval], indices[nval:]
    train_ds = train_loader.dataset
    val_ds = PolypDataset(train_img_dir, train_gt_dir, args.trainsize, is_train=False)
    if getattr(args, 'recipe', 'baseline') == 'pid':
        train_ds.aug.copypaste_prob = 0
    print(f"[Data] Copy-paste probability: {train_ds.aug.copypaste_prob}")
    train_loader = DataLoader(Subset(train_ds, train_ids), batch_size=args.batchsize,
                              shuffle=True, num_workers=num_workers, pin_memory=True,
                              # v2 has no BN after global pooling and historically
                              # trains the last singleton batch (164 updates/epoch).
                              drop_last=(args.model not in PID_V2_MODELS or
                                         args.model.startswith('pid_hardgate_ablation_') or
                                         args.model.startswith('polyppid_v2') or
                                         args.model in ('pid_unet_v2_hardgate', 'pid_unet')))
    val_loader = DataLoader(Subset(val_ds, val_ids), batch_size=args.batchsize,
                            shuffle=False, num_workers=num_workers)
    with open(log_root / f'{tag}_config.json', 'w', encoding='utf-8') as handle:
        json.dump({'config': vars(args), 'train': [train_ds.images[i] for i in train_ids],
                   'validation': [val_ds.images[i] for i in val_ids]}, handle, indent=2)
    print(f"[Data] Training pairs: {len(train_loader.dataset)} | Validation pairs: {len(val_loader.dataset)}")

    # 3. Build Model & Loss
    print(f"[Init] Initializing model '{args.model}'...")
    model = get_model(args.model)
    loss_fn = get_loss(args.loss)

    optimizer, opt_name = build_optimizer(args, model)

    # 4. Logger, Checkpointer, and Evaluator
    logger = Logger(log_dir=log_root, model_name=tag)
    checkpointer = Checkpointer(save_dir=snapshot_root, model_name=tag,
                                save_periodic=not getattr(args, 'no_periodic', False))
    val_evaluator = Evaluator(data_root=data_root, model=model, device=device, testsize=args.trainsize)
    trainer = Trainer(model, optimizer, loss_fn, args, logger, checkpointer)

    # 5. Resume from checkpoint (optional)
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

    # 6. Training Loop
    print(f"[Init] Optimizer: {opt_name} | lr={args.lr}")
    print(f"\n[Train] Starting training from epoch {start_epoch} to {args.epochs}...")

    for epoch in range(start_epoch, args.epochs + 1):
        train_stats = trainer.train_one_epoch(train_loader, epoch)
        val_metrics = trainer.validate(val_loader, val_evaluator)
        logger.log(epoch, train_stats, val_metrics)
        checkpointer.save(model, optimizer, epoch, val_metrics,
                          training_state=trainer.training_state_dict())

    logger.close()

    # 7. Final Cross-Dataset Evaluation on Best Checkpoint
    best_weights = checkpointer.get_best_path()
    all_results = None
    if os.path.exists(best_weights):
        print(f"\n============================================================")
        print(f"RUNNING FINAL BENCHMARK ON BEST MODEL: {best_weights}")
        print(f"============================================================")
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

        # Edge AI Hardware efficiency
        print(f"\n[Evaluation] Profiling Edge AI & Hardware efficiency...")
        efficiency = evaluator.benchmark_efficiency(measure_cpu=True)

        # Benchmark accuracy across all 5 test sets
        use_tta = getattr(args, 'tta', False)
        print(f"\n[Evaluation] Running benchmark across 5 datasets (TTA={use_tta})...")
        results = evaluator.evaluate_all(save_results_dir=results_dir, use_tta=use_tta)

        # Save metrics
        evaluator.print_table(results, efficiency=efficiency, model_name=tag)
        evaluator.save_csv(results, path=os.path.join(results_dir, 'metrics.csv'), efficiency=efficiency)
        evaluator.save_latex(results, path=os.path.join(results_dir, 'metrics.tex'), efficiency=efficiency)
        all_results = results

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Train Polyp Segmentation Network")
    parser.add_argument('--run_name', type=str, default=None, help='Separate experiment output directory name')
    parser.add_argument('--output_root', type=str, default='.',
                        help='Root for logs/snapshots/results; use a mounted Drive path for persistent Colab output')
    parser.add_argument('--recipe', choices=['baseline', 'pid'], default='baseline',
                        help='baseline: Adam 1e-4, /10 every 50 epochs, copy-paste 0.35 (all models); '
                             'pid: AdamW 3e-4, 5-epoch warm-up + cosine, no copy-paste')
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--scheduler', choices=['step', 'cosine'], default=None)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--boundary_weight', type=float, default=0.2)
    parser.add_argument('--model', type=str, default='pranet', help=f'Model name. Available: {list_models()}')
    parser.add_argument('--loss', type=str, default='structure_loss', help=f'Loss name. Available: {list_losses()}')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for single run (default: 42)')
    parser.add_argument('--seeds', nargs='*', type=str, default=None,
                        help='Seed or list of seeds (e.g. --seeds 42 or --seeds 42 3407 1234 or --seeds 42,3407)')
    parser.add_argument('--multiseed', action='store_true', default=False,
                        help='Enable multi-seed training mode')
    parser.add_argument('--fast', action='store_true', default=False,
                        help='Fast mode: train at single scale 352x352 (speeds up training 3x to 5x)')
    parser.add_argument('--legacy_multiscale', action='store_true', default=False,
                        help='Legacy sequential 3-pass multi-scale per batch (slow, ~8 hours)')
    parser.add_argument('--tta', action='store_true', default=False,
                        help='Enable Test-Time Augmentation (Horizontal Flip Ensembling) during final benchmark')
    parser.add_argument('--no_amp', action='store_true', default=False,
                        help='Disable Automatic Mixed Precision (AMP)')
    parser.add_argument('--batchsize', type=int, default=8,
                        help='Batch size (default: 8 to prevent CUDA OOM on Colab T4)')
    parser.add_argument('--epochs', type=int, default=100, help='Total training epochs')
    parser.add_argument('--data_root', type=str, default='./data', help='Dataset root path')
    parser.add_argument('--no_periodic', action='store_true', default=False,
                        help='Disable periodic snapshots every 10 epochs, keeping only the best checkpoint')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint (.pth) to resume training from.')
    args = parser.parse_args()
    args.amp = not args.no_amp

    if args.run_name and (args.run_name in {'.', '..'} or any(c in args.run_name for c in '/\\')):
        parser.error('--run_name must be a directory name, not a path')

    resolve_recipe(args)
    # Enforce Fixed PraNet Hyperparameters
    args.trainsize = 352
    args.clip = 0.5
    args.decay_rate = 0.1
    args.decay_epoch = 50

    seeds = parse_seeds(args)
    if args.resume and len(seeds) != 1:
        parser.error('--resume requires one seed matching the saved run')

    if len(seeds) == 1:
        # Standard Single Seed Run
        seed = seeds[0]
        args.seed = seed
        train_single_run(args, seed, run_name=args.run_name or args.model)
    else:
        # Multi-seed Benchmark Run
        print(f"\n============================================================")
        print(f"MULTI-SEED BENCHMARK MODE: {len(seeds)} SEEDS {seeds}")
        print(f"============================================================")
        for idx, seed in enumerate(seeds, 1):
            print(f"\n>>> [Multi-Seed {idx}/{len(seeds)}] Starting Run for Seed: {seed} <<<")
            args.seed = seed
            run_name = f"{args.run_name or args.model}_seed{seed}"
            train_single_run(args, seed, run_name=run_name)
        print(f"\n[Done] Multi-seed evaluation completed for all seeds: {seeds}.")


if __name__ == '__main__':
    main()
