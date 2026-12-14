"""Archived atlas plates (10-12) re-set in the paper's typography.

The plotting code of analysis/visual_atlas is executed unchanged except for typography and the
third colour: serif type, small plain panel letters, no plate banner, no bold notes, and the
violet series drawn in grey ink. Data, marks and layout come from the original modules.
Outputs go to paper/jige/figs/atlas only; nothing is written to processed_data or figures/."""
import sys, inspect, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
import analysis.visual_atlas.base as base
import analysis.visual_atlas.boundaries as boundaries
import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = HERE.parent/'figs/atlas'; PREV = HERE.parent/'build/previews'
mpl.rcParams.update({'font.family': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'axes.titleweight': 'normal'})
K, M = base.K, base.M
GREY = base.tint(K, .55)

def page(title, right, h=6.25):
    return plt.figure(figsize=(8.7, h))          # the plate banner is replaced by the LaTeX caption

def ax(f, box, title='', grid='y'):
    a = f.add_axes(box); a.set_axisbelow(True)
    if grid: a.grid(axis=grid, color=base.S, linewidth=.54, alpha=.82)
    if title:
        m = re.match(r'([A-Z])\s+(.*)', title); L, t = (m.group(1), m.group(2)) if m else ('', title)
        y = 1+0.123/(box[3]*f.get_figheight())
        if L: a.text(0, y, L, ha='left', va='bottom', fontsize=9.4, color=K, transform=a.transAxes)
        a.text(.19/(box[2]*f.get_figwidth()) if L else 0, y, t, ha='left', va='bottom', fontsize=10.4, color=K, transform=a.transAxes)
    return a

def save(f, name):
    f.savefig(OUT/(name+'.pdf'), metadata={'CreationDate': None, 'ModDate': None, 'Creator': 'Physical response study'}, dpi=380)
    f.savefig(PREV/(name+'.png'), dpi=128); plt.close(f); print('rendered', name, flush=True)

def run(module, fn, edits=()):
    src = inspect.getsource(module).replace('from .base import *', '')
    src = re.sub(r",weight='bold'(?=[,)])", '', src)
    for a, b in edits:
        assert a in src, a; src = src.replace(a, b)
    ns = dict(base.__dict__); ns.update(page=page, ax=ax, save=save, V=GREY, put=lambda *a, **k: None)
    ns['__name__'] = module.__name__
    exec(compile(src, module.__file__, 'exec'), ns); ns[fn]()

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    PREV.mkdir(parents=True, exist_ok=True)
    run(boundaries, 'ambiguity')
    run(boundaries, 'history')
