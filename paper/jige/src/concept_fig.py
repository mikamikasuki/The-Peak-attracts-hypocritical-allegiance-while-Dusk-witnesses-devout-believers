"""Concept schematic for the introduction (Peak -> mechanism -> Dusk).
Illustrative curves only: no mark in this figure is data."""
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'paper/workshop/src'))
import figures as W
K, G, B, S = W.K, W.G, W.B, W.S
ink = W.ink
OUT = HERE.parent/'figs'; PREV = HERE.parent/'build/previews'
mpl.rcParams.update({'font.family': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'axes.unicode_minus': True})

f = plt.figure(figsize=(3.5, 1.24))
xs = [.035, .375, .715]; wd = .25; y0, h = .25, .50
pa = f.add_axes([xs[0], y0, wd, h]); pm = f.add_axes([xs[1], y0-.035, wd, h+.06]); pd = f.add_axes([xs[2], y0, wd, h])

def frame(a, xl):
    a.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
    for s in ('top', 'right'): a.spines[s].set_visible(False)
    for s in ('left', 'bottom'): a.spines[s].set(lw=.6, color=K)
    a.set_xlabel(xl, fontsize=5.6, labelpad=1.5, color=K)

# The Peak: approval keeps rising, physical utility peaks and falls
x = np.linspace(0, 1, 200)
app = .08 + .84*(1-np.exp(-2.6*x)); utl = .08 + 1.25*x - 1.25*x**2
from matplotlib.colors import LinearSegmentedColormap
gp = pa.fill_between(x, utl, app, color='none', lw=0)
imp = pa.imshow(np.minimum(np.linspace(0, 1, 256), .7)[None, :]**1.6, vmin=0, vmax=1, cmap=LinearSegmentedColormap.from_list('peak', [ink(G, .014), ink(G, .224)]),
                extent=(0, 1, 0, 1), aspect='auto', origin='lower', zorder=0, interpolation='bicubic')
imp.set_clip_path(gp.get_paths()[0], transform=pa.transData)
pa.set(xlim=(0, 1), ylim=(0, 1))
pa.plot(x, app, c=G, lw=1.3); pa.plot(x, utl, c=B, lw=1.3)
pa.text(.98, .96, 'approval', fontsize=5.7, color=G, ha='right', va='bottom')
pa.text(.47, .26, 'physical utility', fontsize=5.7, color=B, ha='center', va='top')
frame(pa, 'budget $n$ →')

# The unchosen: selection meets physics
pm.axis('off'); pm.set(xlim=(0, 1), ylim=(0, 1))
cx = np.linspace(.12, .88, 5); fh = [.08, .05, .10, .06, .13]
for i, (c, hh) in enumerate(zip(cx, fh)):
    sel = i == 4; col = G if sel else ink(B, .45)
    pm.plot([c, c], [.60, .80], c=col, lw=.9 if sel else .6, zorder=1)
    pm.plot(c, .84, 'o', ms=4.6, mfc=col if sel else 'white', mec=col, mew=.8, zorder=2)
    pm.add_patch(plt.Rectangle((c-.045, .60-hh), .09, hh, color=col, lw=0))
# the unchosen: commands a larger budget selects less often (w_i < 0)
ub = .47; ux0, ux1 = cx[0]-.045, cx[3]+.045
pm.plot([ux0, ux0, ux1, ux1], [ub+.025, ub, ub, ub+.025], c=B, lw=.5, solid_capstyle='butt')
pm.text((ux0+ux1)/2, ub-.04, 'the unchosen, $w_i<0$', fontsize=5.5, color=B, ha='center', va='top')
pm.annotate('', (.93, .965), (.07, .965), arrowprops=dict(arrowstyle='->', lw=.5, color=K, shrinkA=0, shrinkB=0))
pm.text(.5, .975, 'verifier rank', fontsize=5.5, color=K, ha='center', va='bottom')
pm.add_patch(FancyBboxPatch((.07, -.03), .86, .2, boxstyle='round,pad=0,rounding_size=.04',
                            fc=ink(G, .10), ec=G, lw=.7, transform=pm.transAxes, clip_on=False))
pm.text(.5, .07, '$D(\\theta)=w^{\\!\\top}\\!f(\\theta)$', fontsize=7.6, color=G, ha='center', va='center')

# The Dusk: what survives when compensation is removed
cpr = np.linspace(0, 1, 200)
ind = .86 - .08*cpr**2; dep = .86 - .78/(1+np.exp(-9*(cpr-.55)))
pd.axhline(.42, c=ink(K, .5), lw=.5, ls=(0, (3, 2)))
# the gap compensation was carrying, darkening as compensation is withdrawn (night falls)
gap = pd.fill_between(cpr, dep, ind, color='none', lw=0)
ramp = np.minimum(np.linspace(0, 1, 256), .7)[None, :]**1.6  # flat beyond 70% of the axis
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list('dusk', [ink(B, .014), ink(B, .252)])
im = pd.imshow(ramp, vmin=0, vmax=1, cmap=cm, extent=(0, 1, 0, 1), aspect='auto', origin='lower', zorder=0, interpolation='bicubic')
im.set_clip_path(gap.get_paths()[0], transform=pd.transData)
pd.set(xlim=(0, 1), ylim=(0, 1))
pd.plot(cpr, ind, c=G, lw=1.3); pd.plot(cpr, dep, c=B, lw=1.3)
xc = cpr[np.argmin(abs(dep-.42))]
pd.plot(xc, .42, 'o', ms=3.0, mfc=B, mec='white', mew=.5, zorder=4)
pd.text(.03, .44, 'pass', fontsize=5.5, color=ink(K, .6), va='bottom')
pd.text(.98, .90, 'devout', fontsize=5.7, color=G, ha='right', va='bottom')
pd.text(.03, .04, 'compensated', fontsize=5.7, color=B, ha='left', va='bottom')
frame(pd, 'less compensation →')

# headings, arrows, take-aways
for xx, t, c, sub, tag in [(xs[0], 'The Peak', G, 'approval ≠ capability', 'what computation\nfavours'),
                          (xs[1], 'The Unchosen', K, 'selection meets physics', 'who gives computation\nits value'),
                          (xs[2], 'The Dusk', B, 'what survives?', 'what physics\npreserves')]:
    cx_ = xx + wd/2
    f.text(cx_, .975, t, fontsize=7.8, color=c, ha='center', va='top')
    f.text(cx_, .02, tag, fontsize=5.6, color=c, ha='center', va='bottom', style='italic', linespacing=.9)
for x0 in (xs[0]+wd+.012, xs[1]+wd+.012):
    f.patches.append(FancyArrowPatch((x0, .48), (x0+.065, .48), transform=f.transFigure,
                                     arrowstyle='-|>', mutation_scale=6, lw=.7, color=ink(K, .55)))
f.add_artist(plt.Line2D([.02, .98], [.135, .135], lw=.4, color=S, transform=f.transFigure))
f.savefig(OUT/'fig0_concept.pdf', metadata={'CreationDate': None, 'ModDate': None})
f.savefig(PREV/'fig0_concept.png', dpi=300)
print('rendered fig0_concept')
