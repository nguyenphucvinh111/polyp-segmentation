import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if (HERE / 'pylib').is_dir():
    sys.path.insert(0, str(HERE / 'pylib'))
import numpy as np
from PIL import Image, ImageDraw

import benchmark
import edge_eval

GREEN, RED = np.array([0, 255, 0], np.float32), (255, 40, 40)

def numbered(folder):
    def key(path):
        digits = re.findall(r'\d+', path.stem)
        return (int(digits[-1]) if digits else 0, path.name)
    return sorted((p for p in Path(folder).iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.tif')),
                  key=key)

class FolderSource:
    def __init__(self, folder, masks=None):
        self.files = numbered(folder)
        if not self.files:
            raise SystemExit(f'no images in {folder}')
        self.masks = Path(masks) if masks and Path(masks).is_dir() else None
        self.name = Path(folder).parent.name if Path(folder).name == 'images' else Path(folder).name

    def frames(self):
        for path in self.files:
            t0 = time.perf_counter()
            frame = np.asarray(Image.open(path).convert('RGB'))
            decode = time.perf_counter() - t0
            mask = None
            if self.masks is not None and (self.masks / path.name).exists():
                mask = np.asarray(Image.open(self.masks / path.name).convert('L')) > 127
            yield frame, decode, mask

class VideoSource:
    def __init__(self, path):
        self.path, self.name = str(path), Path(path).stem
        info = subprocess.run(['gst-discoverer-1.0', self.path], capture_output=True, text=True).stdout
        width, height = re.search(r'Width:\s*(\d+)', info), re.search(r'Height:\s*(\d+)', info)
        if not (width and height):
            raise SystemExit(f'gst-discoverer-1.0 found no video stream in {path}:\n{info}')
        self.width, self.height = int(width.group(1)), int(height.group(1))
        rate = re.search(r'Frame rate:\s*(\d+)/(\d+)', info)
        self.fps = int(rate.group(1)) / int(rate.group(2)) if rate and int(rate.group(2)) else None

    def frames(self):
        command = ['gst-launch-1.0', '-q', 'filesrc', f'location={self.path}', '!', 'decodebin', '!', 'videoconvert',
                   '!', 'video/x-raw,format=RGB', '!', 'fdsink', 'fd=1']
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        size = self.width * self.height * 3
        try:
            while True:
                t0 = time.perf_counter()
                data = process.stdout.read(size)
                if len(data) < size:
                    break
                frame = np.frombuffer(data, np.uint8).reshape(self.height, self.width, 3)
                yield frame, time.perf_counter() - t0, None
        finally:
            process.kill()
            process.wait()

def outline(mask):
    inner = mask.copy()
    inner[1:, :] &= mask[:-1, :]
    inner[:-1, :] &= mask[1:, :]
    inner[:, 1:] &= mask[:, :-1]
    inner[:, :-1] &= mask[:, 1:]
    edge = mask & ~inner
    thick = edge.copy()
    thick[1:, :] |= edge[:-1, :]
    thick[:-1, :] |= edge[1:, :]
    thick[:, 1:] |= edge[:, :-1]
    thick[:, :-1] |= edge[:, 1:]
    return thick

def overlay(frame, pred):
    out = frame.astype(np.float32)
    out[pred] = 0.55 * out[pred] + 0.45 * GREEN
    return out.astype(np.uint8)

def segment(runner, frame):
    times = {}
    t0 = time.perf_counter()
    x = edge_eval.prepare(Image.fromarray(frame))
    t1 = time.perf_counter()
    logits = runner(x)
    t2 = time.perf_counter()
    pred = edge_eval.postprocess(logits, frame.shape[0], frame.shape[1]) > 0.5
    t3 = time.perf_counter()
    shown = overlay(frame, pred)
    t4 = time.perf_counter()
    times.update(preprocess=t1 - t0, inference=t2 - t1, postprocess=t3 - t2, overlay=t4 - t3)
    return pred, shown, times

def panel(frame, shown, gt, label):
    if gt is not None and gt.shape == frame.shape[:2]:
        shown = shown.copy()
        shown[outline(gt)] = RED
    both = np.concatenate([frame, shown], axis=1)
    height, width = both.shape[:2]
    both = np.pad(both, ((0, height % 2), (0, width % 2), (0, 0)))
    picture = Image.fromarray(both)
    draw = ImageDraw.Draw(picture)
    draw.rectangle([0, 0, 8 + 7 * len(label), 18], fill=(0, 0, 0))
    draw.text((4, 4), label, fill=(255, 255, 255))
    return np.asarray(picture)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--precision', default='fp16', choices=['fp16', 'fp32'])
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--video', help='video file (anything GStreamer decodes)')
    source.add_argument('--frames', help='folder of frames, sorted by the number in the name')
    parser.add_argument('--masks', help='ground-truth masks with the same names (default: ../masks of --frames)')
    parser.add_argument('--fps', type=float, help='frame rate of the output video (default: the source, else 25)')
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--no_video', action='store_true', help='timing pass only')
    parser.add_argument('--out', default=str(HERE / 'results' / 'demo'))
    args = parser.parse_args()

    if args.video:
        src = VideoSource(args.video)
    else:
        folder = Path(args.frames) if args.frames else HERE / 'TestDataset' / 'CVC-ColonDB' / 'images'
        src = FolderSource(folder, args.masks or folder.parent / 'masks')
    engine = HERE / 'engines' / f'{args.model}_{args.precision}.engine'
    if not engine.exists():
        raise SystemExit(f'{engine} not found: run build_engines.sh first')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f'{args.model}_{args.precision}_{src.name}'
    runner = benchmark.TrtRunner(engine)

    first = next(iter(src.frames()))[0]
    x = edge_eval.prepare(Image.fromarray(first))
    for _ in range(args.warmup):
        runner(x)

    monitor = benchmark.Tegrastats().start()
    started = time.monotonic()
    stages = {k: [] for k in ('decode', 'preprocess', 'inference', 'postprocess', 'overlay')}
    polyp_frames, count, size = 0, 0, None
    for frame, decode, _ in src.frames():
        pred, _, times = segment(runner, frame)
        stages['decode'].append(decode)
        for key, value in times.items():
            stages[key].append(value)
        polyp_frames += bool(pred.any())
        count += 1
        size = size or (frame.shape[1], frame.shape[0])
    ended = time.monotonic()
    monitor.stop()
    ms = {k: [1000 * v for v in values] for k, values in stages.items()}
    pipeline = [a + b + c + d for a, b, c, d in zip(ms['preprocess'], ms['inference'], ms['postprocess'], ms['overlay'])]
    with_decode = [p + d for p, d in zip(pipeline, ms['decode'])]
    power = monitor.summary(started + 1, ended)
    result = {'model': args.model, 'precision': args.precision, 'engine': engine.name,
              'source': args.video or str(src.files[0].parent), 'source_name': src.name, 'frames': count, 'width': size[0], 'height': size[1],
              'frames_with_polyp_predicted': polyp_frames,
              'ms': {**{k: benchmark.stats(v) for k, v in ms.items()}, 'pipeline': benchmark.stats(pipeline),
                     'with_decode': benchmark.stats(with_decode)},
              'pipeline_fps': 1000.0 / float(np.mean(pipeline)), 'with_decode_fps': 1000.0 / float(np.mean(with_decode)),
              'wall_fps': count / (ended - started), 'power_w': (power or {}).get('power_w'), 'tegrastats': power}
    print(f"{tag}: {count} frames {size[0]}x{size[1]}  pipeline {result['pipeline_fps']:.1f} FPS "
          f"(mean {np.mean(pipeline):.1f} ms, p99 {result['ms']['pipeline']['p99']:.1f} ms)  with decode "
          f"{result['with_decode_fps']:.1f} FPS  power {result['power_w']} W")

    if not args.no_video:
        if not shutil.which('gst-launch-1.0'):
            raise SystemExit('gst-launch-1.0 not found: cannot write the video (use --no_video)')
        fps = args.fps or getattr(src, 'fps', None) or 25
        video = out / f'{tag}.mp4'
        label = f"{args.model} {args.precision.upper()} TensorRT | {result['pipeline_fps']:.0f} FPS (pipeline, Jetson)"
        width, height = 2 * size[0] + (2 * size[0]) % 2, size[1] + size[1] % 2
        num, den = (int(round(fps * 1000)), 1000)
        command = ['gst-launch-1.0', '-q', '-e', 'fdsrc', 'fd=0', '!',
                   f'rawvideoparse', f'width={width}', f'height={height}', 'format=rgb', f'framerate={num}/{den}', '!',
                   'videoconvert', '!', 'video/x-raw,format=I420', '!', 'x264enc', 'speed-preset=medium', 'bitrate=4000',
                   '!', 'video/x-h264,profile=high', '!', 'h264parse', '!', 'mp4mux', '!', 'filesink', f'location={video}']
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        for frame, _, gt in src.frames():
            if (frame.shape[1], frame.shape[0]) != size:
                frame = np.asarray(Image.fromarray(frame).resize(size, Image.BILINEAR))
                gt = None
            _, shown, _ = segment(runner, frame)
            encoder.stdin.write(panel(frame, shown, gt, label).tobytes())
        encoder.stdin.close()
        error = encoder.stderr.read().decode(errors='replace')
        encoder.wait()
        if encoder.returncode != 0 or not video.exists():
            raise SystemExit(f'GStreamer failed ({encoder.returncode}): {error[:500]}')
        result.update(video=video.name, video_mb=video.stat().st_size / 2 ** 20, video_fps=fps, encoder=' '.join(command))
        print(f'written {video} ({result["video_mb"]:.1f} MB, {fps:g} FPS)')
    (out / f'{tag}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
