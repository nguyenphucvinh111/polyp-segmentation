from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT_DIR = Path(__file__).resolve().parent / 'fonts'
FONTS = sorted(FONT_DIR.glob('lmroman8-*.otf'))
for _f in FONTS:
    font_manager.fontManager.addfont(str(_f))
SERIF = ['Latin Modern Roman'] if FONTS else ['cmr10']

OURS = '#C23B22'
OTHER = '#5F6368'
FRONT = '#80868B'
TEXT = '#222222'
ERROR = '#E8231B'

NAMES = {'polyporient': 'PolypOrient', 'pranet': 'PraNet', 'unet': 'U-Net', 'cmunext': 'CMUNeXt',
         'edanet_orig': 'EDANet', 'enet_orig': 'ENet', 'mkunet': 'MK-UNet', 'tinyunet': 'TinyU-Net',
         'espnetv2_orig': 'ESPNetv2', 'fast_scnn': 'Fast-SCNN', 'nanonet_orig': 'NanoNet-A', 'malunet': 'MALUNet',
         'egeunet_orig': 'EGE-UNet', 'dhrnet': 'DHR-Net', 'edanet_eq': 'EDANet-eq'}
SETS = {'CVC-300': 'CVC-300', 'CVC-ClinicDB': 'ClinicDB', 'CVC-ColonDB': 'ColonDB', 'ETIS-LaribPolypDB': 'ETIS', 'Kvasir': 'Kvasir'}

def apply():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': SERIF, 'axes.unicode_minus': bool(FONTS),
        'mathtext.fontset': 'custom' if FONTS else 'cm', 'mathtext.rm': 'Latin Modern Roman',
        'mathtext.it': 'Latin Modern Roman:italic', 'mathtext.bf': 'Latin Modern Roman:bold', 'mathtext.fallback': 'cm',
        'axes.formatter.use_mathtext': True, 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.minor.width': .4,
        'axes.edgecolor': '#444444', 'axes.labelcolor': TEXT, 'xtick.color': '#444444', 'ytick.color': '#444444',
        'grid.color': '#E6E6E6', 'grid.linewidth': .5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': .02})

NDASH = '\u2013' if FONTS else '{'
TEXT_MM = 136
SUP_MM = 166

def save_exact(fig, out, dpi=300):
    with plt.rc_context({'savefig.bbox': 'standard'}):
        fig.savefig(out, pad_inches=0, dpi=dpi)
        fig.savefig(out.with_suffix('.png'), pad_inches=0, dpi=200)

def contrast(hex_a, hex_b='#FFFFFF'):
    def lum(h):
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [v / 12.92 if v <= .03928 else ((v + .055) / 1.055) ** 2.4 for v in c]
        return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]
    a, b = sorted((lum(hex_a), lum(hex_b)), reverse=True)
    return (a + .05) / (b + .05)

if __name__ == '__main__':
    for name, colour in (('OURS', OURS), ('OTHER', OTHER), ('FRONT', FRONT), ('TEXT', TEXT), ('ERROR on black', ERROR)):
        print(name, colour, round(contrast(colour, '#000000' if 'black' in name else '#FFFFFF'), 2))
