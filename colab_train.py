"""Train the planned runs of the PolypOrient revision on Google Colab, with the outputs on Google Drive.

    python colab_train.py --model polyporient --seeds 43 44     # plain runs of one network
    python colab_train.py --stage 1b                            # every run of a stage
    python colab_train.py --stage 3a --model edanet_orig        # the runs of one network in a stage

Training writes to the local disk of the runtime. Every --backup_minutes minutes and once more after the last
epoch, train.py copies the log, the best weights and the last checkpoint of the run to <drive>/runs/backup/<run>,
so that a run interrupted by a disconnection continues from that copy when the same command is run again with the
same Google account; a run lost during its final test then only repeats the test. For PraNet and U-Net such a copy
takes about 0.5 GB, and Google Drive may keep the copies it replaces in its trash. A finished run copies its logs,
settings, test results and selected weights to <drive>/runs, deletes its copy in <drive>/runs/backup and is skipped
afterwards. When every requested run is finished, the logs, test results and selected weights of these runs go to
one file, <drive>/<label>.zip.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import zipfile

SPLIT = 'paper/data/split_v2/development_split_v2.csv'
SPLIT_SHA256 = 'c9068775514801cbb6f5fa459a764c84e04ab59656bf99ed6578c99b7dc36e0f'
CORE = ['polyporient', 'polyporient_abl_no_rr', 'polyporient_abl_no_rr_wide', 'polyporient_abl_c4',
        'edanet_orig', 'mkunet', 'pranet', 'pranet:scratch']
OTHERS = ['unet', 'cmunext', 'fast_scnn', 'espnetv2_orig', 'enet_orig', 'nanonet_orig', 'tinyunet', 'malunet',
          'egeunet_orig', 'dhrnet', 'polyporient_abl_no_aci', 'polyporient_abl_no_fov', 'polyporient_abl_global_std',
          'edanet_eq', 'polyporient_abl_c2_wide']
TUNED = ['edanet_orig', 'mkunet', 'tinyunet', 'unet', 'egeunet_orig', 'malunet', 'dhrnet', 'polyporient']
STEPS = 161                      # training steps per epoch with every training image (1,295 images, batch 8)
KEEP = ('epoch', 'model_name', 'model_architecture', 'state_dict', 'metrics')


def job(model, seed, lr=None, fraction=None, extra=''):
    """One run: `model` is a registry name, or `pranet:scratch` for PraNet without ImageNet pretraining."""
    name, _, variant = model.partition(':')
    flags = '--no_pretrained' if variant == 'scratch' else ''
    tag = f'v2_{name}' + (f'_{variant}' if variant else '')
    if lr:
        tag += f'_lr{lr:g}'
        flags += f' --lr {lr}'
    if fraction:
        tag += f'_f{int(round(fraction * 100)):03d}'
        flags += f' --fraction {fraction} --steps_per_epoch {STEPS}'
    if extra:
        tag += '_' + extra.strip('-').replace('_', '')
        flags += f' {extra}'
    return dict(tag=f'{tag}_s{seed}', key=model, model=name, seed=seed, flags=flags.strip())


# The seeds were fixed before any run: 42, 43 and 44 for every repeated configuration, 45 and 46 in addition for
# PolypOrient and its 4-orientation variant. Stages 4d (the scrambled-ring control, and seeds 43 and 44 of the
# same-compute variants) and 6b were added on 1 January 2027, after the runs with seeds 43 and 44 of ten
# configurations and before any run with seed 42. Stage 5, the E(2)-U-Net of Ghyselinck et al. with 8 orientations,
# was added on the same day, before any run of it; if one of its epochs on a T4 takes more than 3 times as long as
# one of PolypOrient, its 4-orientation version (e2unet_c4) replaces it in this stage before the first run counts.
STAGES = {
    '1a': [job(m, 42) for m in CORE + ['polyporient_abl_c2', 'polyporient_abl_c4_wide']],
    '1b': [job(m, 43) for m in CORE + ['polyporient_abl_c2']],
    '1c': [job(m, 44) for m in CORE + ['polyporient_abl_c2']],
    '2': [job(m, 42) for m in OTHERS],
    '3a': [job(m, 42, lr=lr) for m in TUNED for lr in (3e-4, 1e-3)],
    '4a': [job(m, s) for s in (45, 46) for m in ('polyporient', 'polyporient_abl_c4')],
    '4b': [job(m, s) for s in (43, 44) for m in ('polyporient_abl_no_aci', 'edanet_eq')],
    '4c': [job(m, s, extra='--no_rot90') for s in (42, 43, 44) for m in ('polyporient', 'polyporient_abl_no_rr')],
    '4d': [job('polyporient_abl_perm', s) for s in (42, 43, 44)]
          + [job(m, s) for s in (43, 44) for m in ('polyporient_abl_c2_wide', 'polyporient_abl_c4_wide')],
    '5': [job('e2unet', s) for s in (42, 43, 44)],
    '6': [job(m, s, fraction=f) for s in (42, 43, 44) for f in (0.1, 0.25, 0.5)
          for m in ('polyporient', 'polyporient_abl_no_rr')],
    '6b': [job('polyporient_abl_no_rr_wide', s, fraction=f) for s in (42, 43, 44) for f in (0.1, 0.25, 0.5)],
}
PLANNED = {j['tag']: j for jobs in STAGES.values() for j in jobs}


def plain_networks(seeds):
    """Networks with a plain run (no option besides --no_pretrained) for each of `seeds` in the plan."""
    keys = dict.fromkeys(j['key'] for j in PLANNED.values() if j['flags'] in ('', '--no_pretrained'))
    return [k for k in keys if all(job(k, s)['tag'] in PLANNED for s in seeds)]


def select(stage=None, model=None, seeds=None):
    """The runs to train; raises ValueError for a run that is not in the plan."""
    if stage is not None:
        if stage not in STAGES:
            raise ValueError(f'unknown stage {stage!r}; stages: {", ".join(STAGES)}')
        jobs = [j for j in STAGES[stage] if (model is None or j['key'] == model) and (not seeds or j['seed'] in seeds)]
        if not jobs:
            networks = ', '.join(dict.fromkeys(j['key'] for j in STAGES[stage]))
            raise ValueError(f'stage {stage} has no run of {model!r} with seeds {seeds}; networks: {networks}')
        return jobs
    if not model or not seeds:
        raise ValueError('give --stage, or --model with --seeds')
    jobs = [job(model, s) for s in seeds]
    missing = [j['seed'] for j in jobs if j['tag'] not in PLANNED]
    if missing:
        raise ValueError(f'{model!r} has no run with seed {missing} in the plan; networks with seeds {seeds}: '
                         + ', '.join(plain_networks(seeds)))
    return jobs


def label(stage=None, model=None, seeds=None):
    name = '_'.join(part for part in (stage and f'stage_{stage}', model and model.replace(':', '_')) if part)
    return name + ''.join(f'_s{s}' for s in seeds or [])


def check_data(data_root):
    """Download the data if needed and check that the split file and the development images are the planned ones."""
    from utils.setup_dataset import setup_dataset
    data = setup_dataset(data_root)
    with open(SPLIT, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != SPLIT_SHA256:
        raise SystemExit(f'the split file changed: {digest}')
    with open(SPLIT, newline='', encoding='utf-8') as f:
        listed = sorted(row['image'] for row in csv.DictReader(f))
    if sorted(os.listdir(os.path.join(data, 'TrainDataset', 'images'))) != listed:
        raise SystemExit('the development images do not match the split file')
    print('split verified:', len(listed), 'development images')
    return data


class Runner:
    def __init__(self, drive, local, data, backup_minutes, test_args=''):
        self.output, self.local, self.data = f'{drive}/runs', local, data
        self.backup_minutes, self.test_args = backup_minutes, test_args

    def finished(self, tag):
        return os.path.exists(f'{self.output}/results/{tag}/per_image.csv')

    def paths(self, tag):
        return dict(logs=f'{self.local}/logs/{tag}', config=f'{self.local}/logs/{tag}_config.json',
                    snapshots=f'{self.local}/snapshots/{tag}', results=f'{self.local}/results/{tag}')

    def clear_local(self, tag):
        paths = self.paths(tag)
        for key in ('logs', 'snapshots', 'results'):
            shutil.rmtree(paths[key], ignore_errors=True)
        if os.path.exists(paths['config']):
            os.remove(paths['config'])

    def prepare(self, tag):
        """Checkpoint to resume from: the local one, else the copy on Drive, else None for a fresh start."""
        paths = self.paths(tag)
        if os.path.exists(f"{paths['snapshots']}/last.pth"):
            shutil.rmtree(paths['results'], ignore_errors=True)
            return f"{paths['snapshots']}/last.pth"
        self.clear_local(tag)
        backup = f'{self.output}/backup/{tag}'
        if all(os.path.exists(f'{backup}/{name}') for name in ('last.pth', 'best.pth', 'train_log.csv')):
            os.makedirs(paths['snapshots'])
            os.makedirs(paths['logs'])
            for name in ('last.pth', 'best.pth'):
                shutil.copyfile(f'{backup}/{name}', f"{paths['snapshots']}/{name}")
            shutil.copyfile(f'{backup}/train_log.csv', f"{paths['logs']}/train_log.csv")
            return f"{paths['snapshots']}/last.pth"
        return None

    def record_attempt(self, tag, resume):
        import torch
        path = f'{self.output}/logs/{tag}/environment.json'
        os.makedirs(os.path.dirname(path), exist_ok=True)
        attempts = json.load(open(path)) if os.path.exists(path) else []
        attempts.append(dict(
            start=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
            resume_epoch=torch.load(resume, map_location='cpu', weights_only=False)['epoch'] if resume else None,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
            commit=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()))
        with open(path, 'w') as f:
            json.dump(attempts, f, indent=1)

    def publish(self, tag):
        """Copy the outputs of a finished run to Drive; per_image.csv goes last because it marks the run as done."""
        import torch
        paths = self.paths(tag)
        os.makedirs(f'{self.output}/logs/{tag}', exist_ok=True)
        for name in os.listdir(paths['logs']):
            shutil.copyfile(f"{paths['logs']}/{name}", f'{self.output}/logs/{tag}/{name}')
        shutil.copyfile(paths['config'], f'{self.output}/logs/{tag}_config.json')
        best = torch.load(f"{paths['snapshots']}/best.pth", map_location='cpu', weights_only=False)
        os.makedirs(f'{self.output}/weights', exist_ok=True)
        torch.save({key: best[key] for key in KEEP if key in best}, f'{self.output}/weights/{tag}.pth')
        os.makedirs(f'{self.output}/results/{tag}', exist_ok=True)
        for name in sorted(os.listdir(paths['results']), key=lambda name: name == 'per_image.csv'):
            if os.path.isfile(f"{paths['results']}/{name}"):
                shutil.copyfile(f"{paths['results']}/{name}", f'{self.output}/results/{tag}/{name}')
        shutil.rmtree(f'{self.output}/backup/{tag}', ignore_errors=True)
        self.clear_local(tag)

    def run(self, j):
        tag = j['tag']
        if self.finished(tag):
            print('done:', tag)
            return
        resume = self.prepare(tag)
        self.record_attempt(tag, resume)
        cmd = [sys.executable, 'train.py', '--model', j['model'], '--seed', str(j['seed']), '--run_name', tag,
               '--output_root', self.local, '--data_root', self.data, '--split', SPLIT, '--cache_images',
               '--no_masks', '--no_periodic', *shlex.split(j['flags']),
               '--backup_dir', f'{self.output}/backup/{tag}', '--backup_minutes', f'{self.backup_minutes:g}']
        if resume:
            cmd += ['--resume', resume]
        cmd += shlex.split(self.test_args)
        print(' '.join(cmd), flush=True)
        subprocess.run(cmd)
        if not os.path.exists(f"{self.paths(tag)['results']}/per_image.csv"):
            raise SystemExit(f'{tag} did not finish; run the same command again to continue it')
        self.publish(tag)


def pack(drive, name, jobs):
    """Zip the logs, test results and selected weights of `jobs` into <drive>/<name>.zip."""
    output = f'{drive}/runs'
    target = f'{drive}/{name}.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        for j in jobs:
            tag = j['tag']
            for path in (f'logs/{tag}/train_log.csv', f'logs/{tag}/environment.json', f'logs/{tag}_config.json',
                         f'results/{tag}/metrics.csv', f'results/{tag}/per_image.csv', f'results/{tag}/efficiency.csv',
                         f'weights/{tag}.pth'):
                if os.path.exists(f'{output}/{path}'):
                    z.write(f'{output}/{path}', path)
    print(target, round(os.path.getsize(target) / 1e6, 2), 'MB')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--stage', choices=list(STAGES), help='train the runs of this stage')
    parser.add_argument('--model', help='registry name, or pranet:scratch; with --stage, only this network')
    parser.add_argument('--seeds', type=int, nargs='+', help='seeds of the runs of --model')
    parser.add_argument('--drive', default='/content/drive/MyDrive/polyporient_revision', help='output folder on Drive')
    parser.add_argument('--local', default='/content/runs', help='training folder on the local disk')
    parser.add_argument('--data_root', default='/content/data', help='dataset folder; downloaded on first use')
    parser.add_argument('--backup_minutes', type=float, default=30.0, help='minutes between two copies to Drive')
    parser.add_argument('--test_args', default='', help='extra options for train.py, only to test this script')
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    try:
        jobs = select(args.stage, args.model, args.seeds)
    except ValueError as e:
        parser.error(str(e))
    name = label(args.stage, args.model, args.seeds)
    print('runs:', ', '.join(j['tag'] for j in jobs), '| outputs:', args.drive)
    runner = Runner(args.drive, args.local, check_data(args.data_root), args.backup_minutes, args.test_args)
    for j in jobs:
        runner.run(j)
    pack(args.drive, name, jobs)
    print(f'finished {name}: download {name}.zip from {args.drive}')


if __name__ == '__main__':
    main()
