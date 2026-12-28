import os

import numpy as np
from PIL import Image

TEST_SETS = ('CVC-300', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir')
EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
SIZE = 352
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)

def pairs(root, dataset):
    image_root, mask_root = os.path.join(root, dataset, 'images'), os.path.join(root, dataset, 'masks')
    images = sorted(f for f in os.listdir(image_root) if f.lower().endswith(EXTENSIONS))
    masks = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(mask_root)) if f.lower().endswith(EXTENSIONS)}
    return [(os.path.join(image_root, f), os.path.join(mask_root, masks[os.path.splitext(f)[0]]))
            for f in images if os.path.splitext(f)[0] in masks]

def read_image(path):
    with open(path, 'rb') as f:
        return Image.open(f).convert('RGB')

def prepare(image):
    image = image.resize((SIZE, SIZE), Image.BILINEAR)
    x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return np.ascontiguousarray(((x - MEAN) / STD)[None], dtype=np.float32)

def load_image(path):
    return prepare(read_image(path))

def load_mask(path):
    with open(path, 'rb') as f:
        mask = np.asarray(Image.open(f).convert('L'), dtype=np.float32)
    return mask / mask.max() if mask.max() > 0 else mask

def _taps(size_in, size_out):
    ratio = np.float32(size_in) / np.float32(size_out)
    src = ratio * (np.arange(size_out).astype(np.float32) + np.float32(0.5)) - np.float32(0.5)
    src = np.maximum(src, np.float32(0))
    low = np.minimum(np.floor(src).astype(np.int64), size_in - 1)
    high = np.minimum(low + 1, size_in - 1)
    weight = np.clip(src - low.astype(np.float32), 0, 1).astype(np.float32)
    return low, high, weight

def resize_bilinear(logits, height, width):
    y0, y1, wy = _taps(logits.shape[0], height)
    x0, x1, wx = _taps(logits.shape[1], width)
    rows = logits[y0] * (1 - wy)[:, None] + logits[y1] * wy[:, None]
    return rows[:, x0] * (1 - wx)[None] + rows[:, x1] * wx[None]

def postprocess(logits, height, width):
    logits = np.asarray(logits, dtype=np.float32).reshape(logits.shape[-2:])
    pred = 1.0 / (1.0 + np.exp(-resize_bilinear(logits, height, width)))
    return (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)

def scores(pred, mask):
    pred = np.clip(pred, 0.0, 1.0).astype(np.float64)
    gt = (np.clip(mask, 0.0, 1.0) > 0.5).astype(np.float64)
    p, g = (pred > 0.5).astype(np.float32), (gt > 0.5).astype(np.float32)
    inter, sp, sg = float((p * g).sum()), float(p.sum()), float(g.sum())
    dice = (2.0 * inter + 1e-8) / (sp + sg + 1e-8)
    iou = (inter + 1e-8) / (sp + sg - inter + 1e-8)
    mae = float(np.mean(np.abs(pred.astype(np.float32) - gt.astype(np.float32))))
    return dice, iou, mae

def summarise(rows):
    table = {}
    for dataset in TEST_SETS:
        mine = [r for r in rows if r['dataset'] == dataset]
        if mine:
            table[dataset] = {k: float(np.mean([r[k] for r in mine])) for k in ('dice', 'iou', 'mae')}
            table[dataset]['images'] = len(mine)
    if len(table) == len(TEST_SETS):
        table['Mean'] = {k: float(np.mean([table[d][k] for d in TEST_SETS])) for k in ('dice', 'iou', 'mae')}
        table['Mean']['images'] = sum(table[d]['images'] for d in TEST_SETS)
    return table
