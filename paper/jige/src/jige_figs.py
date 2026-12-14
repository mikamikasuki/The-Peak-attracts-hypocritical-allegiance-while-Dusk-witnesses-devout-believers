"""Figures for the JiGE paper. Every mark comes from archived data; nothing is simulated here."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Arc
from matplotlib.colors import ListedColormap, BoundaryNorm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'paper/workshop/src'))
import figures as W  # palette and rcParams of the project
OUTDIR = HERE.parent/'figs'; OUTDIR.mkdir(exist_ok=True)
PREV = HERE.parent/'build/previews'; PREV.mkdir(parents=True, exist_ok=True)
K, G, B, V, S = W.K, W.G, W.B, W.V, W.S
ink, note = W.ink, W.note
A = ROOT/'processed_data/jige_analysis'
WD = ROOT/'paper/workshop/data'
mpl.rcParams.update({'font.size': 7.6, 'axes.labelsize': 7.6, 'xtick.labelsize': 7.0, 'ytick.labelsize': 7.0,
                     'font.family': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'axes.unicode_minus': True, 'axes.titleweight': 'normal'})
from matplotlib.colors import LinearSegmentedColormap
SEQ = LinearSegmentedColormap.from_list('prussian', ['#F5F6F7', ink(B, .28), ink(B, .58), ink(B, .86)])   # one hue: more is darker
GREY = ink(K, .55)
def letter(f, x, y, L): f.text(x, y, L, color=K, fontsize=7.8, weight='normal')

def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))
ROUTES = ['gpt-6-luna', 'gpt-6.1-terra', 'gpt-6.2-sol', 'gpt-6.2-astra',
          'claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5', 'claude-fable-5-2']
SHORT = dict(zip(ROUTES, ['Luna', 'Terra', 'Sol', 'Astra', 'Haiku', 'Sonnet', 'Opus', 'Fable']))
BROAD = {'gpt-6-luna', 'claude-haiku-5-5'}
RC = {r: (G if r in BROAD else (B if r.startswith('gpt') else GREY)) for r in ROUTES}
MK = {r: ('o' if r.startswith('gpt') else 'D') for r in ROUTES}

def save(f, name):
    f.savefig(OUTDIR/(name+'.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    f.savefig(PREV/(name+'.png'), dpi=170); plt.close(f); print('rendered', name, flush=True)

def head(f, ax, letter, title, sub=None):
    bb = ax.get_position()
    f.text(bb.x0-0.004, bb.y1+0.075, letter, color=K, fontsize=7.8, va='bottom')
    f.text(bb.x0+0.018, bb.y1+0.075, title, color=K, fontsize=8.2, va='bottom')
    if sub: f.text(bb.x0, bb.y1+0.022, sub, color=W.M, fontsize=6.9, va='bottom')

def tidy(ax, grid='y'):
    ax.set_axisbelow(True)
    if grid: ax.grid(axis=grid, lw=.4, c=S)

def cases():
    out = []
    for prov, folder in (('openai', 'processed_data/cross_model_confirmatory/openai'),
                         ('anthropic', 'processed_data/cross_model_confirmatory/anthropic/cohorts/main')):
        out += [dict(c, provider=prov) for c in load(ROOT/folder/'score.json')['cases']]
    return out

FX = {f['id']: f for f in load(ROOT/'preregistrations/cross_model_confirmatory/fixtures.json')['fixtures']}
WIN = load(A/'speed_windows.json')

def coupled(kind='window', key='all', grid=True):
    fr = load(A/'frontier_coupled.json'); pr = np.array(fr['prices']); z = np.array(fr[kind][key])
    if grid:
        keep = [i for i, x in enumerate(pr) if abs(x-.045) > 1e-9]; return pr[keep], z[:, keep], fr
    return pr, z, fr

# ------------------------------------------------------------------ treasure-map scroll (teaser header)
def treasure_scroll(f, y0, h, W_in):
    """Hand-drawn parchment scroll carrying the KUN pipeline. Decorative: no data."""
    from matplotlib.patches import Ellipse, Circle, Polygon, Arc, PathPatch
    from matplotlib.path import Path as MPath
    from scipy.interpolate import CubicSpline
    rng = np.random.default_rng(7)
    H_in = h*f.get_figheight()
    ax = f.add_axes([0, y0, 1, h]); ax.set_xlim(0, W_in); ax.set_ylim(0, H_in); ax.axis('off')
    PAPER, INKC, RED = '#f4e9cd', '#56402a', '#b5524a'
    xl, xr, yb, yt = .34, W_in-.34, .095, H_in-.095
    # torn, slightly wavy sheet
    nx = 220; xs = np.linspace(xl, xr, nx)
    top = yt + .010*np.sin(xs*7.3) + .006*rng.standard_normal(nx)
    bot = yb + .010*np.sin(xs*5.1+1) + .006*rng.standard_normal(nx)
    for k in rng.choice(np.arange(10, nx-10), 5, replace=False): bot[k:k+3] += .018
    for k in rng.choice(np.arange(10, nx-10), 4, replace=False): top[k:k+3] -= .016
    sheet = Polygon(np.r_[np.c_[xs, bot], np.c_[xs[::-1], top[::-1]]], closed=True, fc=PAPER, ec='#a88a5c', lw=.5, zorder=1)
    ax.add_patch(sheet)
    # age: stains, burnt rim, creases
    for _ in range(26):
        e = Ellipse((rng.uniform(xl, xr), rng.uniform(yb, yt)), rng.uniform(.15, .7), rng.uniform(.08, .35),
                    angle=rng.uniform(0, 180), fc='#b8955a', alpha=rng.uniform(.02, .05), lw=0, zorder=1.1)
        ax.add_patch(e); e.set_clip_path(sheet)
    rim = Polygon(sheet.get_xy(), closed=True, fc='none', ec='#b08c55', lw=6, alpha=.13, zorder=1.2); ax.add_patch(rim); rim.set_clip_path(sheet)
    for xc in (xl+(xr-xl)/3, xl+2*(xr-xl)/3):
        ln, = ax.plot([xc+.01, xc-.01], [yb, yt], c='#b08c55', lw=.4, alpha=.25, zorder=1.3); ln.set_clip_path(sheet)
    # rolled ends: hand-rolled paper, a little skewed, bulging and creased, spiral showing at each end
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list('roll', ['#b39468', '#f7ecd2'])
    RE = '#8a6d45'
    for side, xc in ((-1, xl-.015), (1, xr+.015)):
        ny_ = 60; yy = np.linspace(.05, H_in-.05, ny_); tq = (yy-yy[0])/(yy[-1]-yy[0])
        skew = side*.018*(tq-.5)                                          # the roll leans slightly
        half = .062 + .010*np.sin(np.pi*tq) + .004*np.sin(tq*17+side) + .0010*rng.standard_normal(ny_)
        left, right = xc+skew-half, xc+skew+half*(1.0+.02*rng.standard_normal(ny_))
        outline = np.r_[np.c_[left, yy], np.c_[right[::-1], yy[::-1]]]
        body = Polygon(outline, closed=True, fc='none', ec=RE, lw=.5, zorder=3, joinstyle='round'); ax.add_patch(body)
        grad = np.linspace(-1, 1, 64)[None, :]
        im = ax.imshow(1-(grad+.25*side)**2, cmap=cm, extent=(xc-.10, xc+.10, yy[0], yy[-1]), aspect='auto', zorder=2.9, interpolation='bicubic')
        im.set_clip_path(body)
        for k in range(4):                                                # creases and the edge of the outer turn
            y1 = rng.uniform(.12, H_in-.25); y2 = y1+rng.uniform(.06, .16); xs_ = xc + rng.uniform(-.03, .03)
            ln, = ax.plot([xs_, xs_+rng.uniform(-.008, .008)], [y1, y2], c=RE, lw=.3, alpha=.6, zorder=3.05); ln.set_clip_path(body)
        lip, = ax.plot(xc+skew-side*.028+.004*np.sin(tq*11), yy, c=RE, lw=.35, alpha=.7, zorder=3.05); lip.set_clip_path(body)
        for yend, tend in ((yy[0], 0), (yy[-1], 1)):                      # spiral of rolled paper at each end
            ex_ = xc+side*.018*(tend-.5); w0 = 2*(half[0] if tend == 0 else half[-1])
            ax.add_patch(Ellipse((ex_, yend), w0*1.02, .042, angle=side*4, fc='#ead8af', ec=RE, lw=.45, zorder=3.1))
            th = np.linspace(0, 5.2*np.pi, 160); rr = (th/th[-1])
            ax.plot(ex_ + .46*w0*rr*np.cos(th), yend + .019*rr*np.sin(th), c=RE, lw=.3, zorder=3.2)
    ax.set_xlim(0, W_in); ax.set_ylim(0, H_in)
    # ---- map vignettes, in the order the story is told: compass, the Peak, the Dusk, a half-buried spring, a lens
    SEP, WASH = '#7a5e3e', '#cdb07c'
    def inkline(xx, yy, lw=.55, c=SEP, z=3.6, a=1):
        ln, = ax.plot(xx, yy, c=c, lw=lw, zorder=z, alpha=a, solid_capstyle='round'); ln.set_sketch_params(.35, 6, 8); return ln
    # compass rose near the start
    ccx, ccy, cr = 1.06, .215, .075
    ax.add_patch(Circle((ccx, ccy), cr, fc='none', ec=SEP, lw=.45, zorder=3.5))
    ax.add_patch(Circle((ccx, ccy), cr*.78, fc='none', ec=SEP, lw=.3, zorder=3.5))
    for k in range(4):
        th = k*np.pi/2; L = cr*1.15; wdt = cr*.22
        tip = (ccx+L*np.sin(th), ccy+L*np.cos(th)); l1 = (ccx+wdt*np.cos(th), ccy-wdt*np.sin(th)); l2 = (ccx-wdt*np.cos(th), ccy+wdt*np.sin(th))
        ax.add_patch(Polygon([tip, l1, (ccx, ccy)], closed=True, fc=SEP, ec=SEP, lw=.3, zorder=3.6))
        ax.add_patch(Polygon([tip, l2, (ccx, ccy)], closed=True, fc=PAPER, ec=SEP, lw=.3, zorder=3.6))
    ax.text(ccx, ccy+cr*1.2, 'N', fontsize=4.8, family='Segoe Print', color=SEP, ha='center', va='bottom', zorder=3.7)
    # the Peak: a mountain range, the summit crowned by a little gold pennant
    ridge = [(1.24, .52), (1.40, .60), (1.50, .565), (1.64, .64), (1.74, .615), (1.86, .705), (1.98, .64), (2.08, .655), (2.22, .60), (2.32, .615), (2.46, .52)]
    ax.add_patch(Polygon(ridge, closed=True, fc=WASH, alpha=.30, lw=0, zorder=3.4))
    rx, ry = zip(*ridge); inkline(rx, ry, lw=.6)
    ax.add_patch(Polygon([(1.86, .705), (1.815, .66), (1.84, .67), (1.86, .655), (1.885, .67), (1.905, .66)], closed=True, fc='#fbf6e8', ec=SEP, lw=.35, zorder=3.6))
    for (xa, ya, xb, yb_) in [(1.86, .705, 1.98, .64), (1.64, .64, 1.74, .615), (2.08, .655, 2.22, .60)]:
        for q in np.linspace(.2, .85, 5):
            px, py = xa+(xb-xa)*q, ya+(yb_-ya)*q
            inkline([px, px-.018], [py-.006, py-.040], lw=.3, a=.8)
    inkline([1.86, 1.86], [.705, .755], lw=.45)
    ax.add_patch(Polygon([(1.86, .755), (1.90, .744), (1.86, .733)], closed=True, fc='#c9a227', ec=SEP, lw=.3, zorder=3.7))
    # the Dusk: the sun setting into still water, two birds heading home
    sx, sy, sr = 3.02, .155, .085
    th = np.linspace(0, np.pi, 60)
    ax.add_patch(Polygon(np.c_[sx+sr*np.cos(th), sy+sr*np.sin(th)], closed=True, fc='#efb766', alpha=.45, ec=SEP, lw=.45, zorder=3.5))
    for a_ in np.linspace(.15, np.pi-.15, 9):
        inkline([sx+sr*1.18*np.cos(a_), sx+sr*1.55*np.cos(a_)], [sy+sr*1.18*np.sin(a_), sy+sr*1.55*np.sin(a_)], lw=.35)
    hx_ = np.linspace(2.62, 3.44, 80); inkline(hx_, sy+.004*np.sin(hx_*40), lw=.5)
    for yy, x1, x2 in [(.135, 2.86, 3.18), (.118, 2.92, 3.12), (.103, 2.97, 3.07)]:
        inkline([x1, x2], [yy, yy], lw=.35, c='#c98f55', a=.7)
    for bx_, by_, s_ in [(2.70, .275, .022), (2.79, .30, .016)]:
        inkline([bx_-s_, bx_-s_/2, bx_], [by_, by_+s_*.45, by_], lw=.4); inkline([bx_, bx_+s_/2, bx_+s_], [by_, by_+s_*.45, by_], lw=.4)
    # a spring lying on its side, half sunk into flat ground beside the trail
    gx = np.linspace(3.84, 4.52, 90); gy = .528 + .004*np.sin(gx*55) + .003*rng.standard_normal(90)
    tt_ = np.linspace(0, 1, 700); turns, cr_ = 6.0, .034
    ax0, ay0, ax1, ay1 = 3.96, .470, 4.40, .640                       # coil axis, slanting out of the ground
    L_ = np.hypot(ax1-ax0, ay1-ay0); ux_, uy_ = (ax1-ax0)/L_, (ay1-ay0)/L_; nx_, ny_ = -uy_, ux_
    ph = 2*np.pi*turns*tt_
    cxs = ax0+(ax1-ax0)*tt_ + nx_*cr_*np.cos(ph) + ux_*.016*np.sin(ph)
    cys = ay0+(ay1-ay0)*tt_ + ny_*cr_*np.cos(ph) + uy_*.016*np.sin(ph)
    from matplotlib.collections import LineCollection
    segs = np.stack([np.c_[cxs[:-1], cys[:-1]], np.c_[cxs[1:], cys[1:]]], axis=1); front = np.sin(ph[:-1]) > 0
    above = Polygon(np.r_[np.c_[gx, gy], [[4.52, .80], [3.84, .80]]], closed=True, fc='none', ec='none', transform=ax.transData)
    for sel, col, lw_ in ((~front, ink(SEP, .55), .4), (front, SEP, .75)):
        lc = LineCollection(segs[sel], colors=[col], linewidths=lw_, zorder=3.5, capstyle='round'); ax.add_collection(lc); lc.set_clip_path(above)
    ex, ey = cxs[-1], cys[-1]
    ax.plot([ex, ex+ux_*.03], [ey, ey+uy_*.03], c=SEP, lw=.7, zorder=3.5, solid_capstyle='round')
    inkline(gx, gy, lw=.55, z=3.6)
    for xh in np.arange(3.90, 4.48, .045):
        inkline([xh, xh-.016], [.520, .498], lw=.3, z=3.6, a=.7)
    for px, py, pr in [(3.93, .531, .009), (4.47, .532, .007), (4.12, .533, .006)]:
        ax.add_patch(Ellipse((px, py), pr*2.4, pr*1.4, fc='#e9dbb8', ec=SEP, lw=.3, zorder=3.7))
    for gx_ in (3.88, 4.42):
        for k in (-1, 0, 1): inkline([gx_, gx_+k*.008], [.528, .548-abs(k)*.006], lw=.3, z=3.6)
    # a lens for what must be measured
    lx, ly, lr = 4.98, .215, .055
    inkline([lx+lr*.72, lx+lr*2.1], [ly-lr*.72, ly-lr*2.1], lw=1.4, c='#8a6d45', z=3.5)
    ax.add_patch(Circle((lx, ly), lr, fc='#f6edd5', alpha=.85, ec=SEP, lw=.7, zorder=3.6))
    inkline([lx-lr*.45, lx-lr*.15], [ly+lr*.35, ly+lr*.55], lw=.35, c='#ffffff', z=3.7)
    # stations and the winding route
    st = [(.86, .50, 'LLM menu', 1), (1.92, .29, 'budget $n$ shifts weight $w$', -1), (3.05, .53, 'contact → outcome $f(\\theta)$', 1),
          (4.12, .28, 'value of search $w^{\\top}f$', -1), (5.00, .52, 'evidence $\\Theta(y)$', 1)]
    X = (5.93, .40)
    ctrl = [(.52, .36), (.86, .50), (1.32, .47), (1.92, .29), (2.48, .34), (3.05, .53), (3.58, .47), (4.12, .28), (4.62, .33), (5.00, .52), (5.45, .50), X]
    P = np.array(ctrl); t = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    tt = np.linspace(0, t[-1], 600); cx, cy = CubicSpline(t, P[:, 0])(tt), CubicSpline(t, P[:, 1])(tt)
    cy = cy + .010*np.sin(tt*9.0)
    RX_, RY_, RCX, RCY = .188, .128, X[0]+.024, X[1]+.042               # the ring that encloses the chest
    keep = ((cx-RCX)/(RX_+.02))**2 + ((cy-RCY)/(RY_+.02))**2 > 1; cx, cy = cx[keep], cy[keep]
    route, = ax.plot(cx, cy, c='#8d6a45', lw=.9, ls=(0, (3.2, 2.4)), zorder=4, solid_capstyle='round')
    route.set_sketch_params(scale=.7, length=7, randomness=14)
    with mpl.rc_context({'mathtext.fontset': 'custom', 'mathtext.rm': 'Segoe Print', 'mathtext.it': 'Segoe Print',
                         'mathtext.bf': 'Segoe Print:bold', 'mathtext.fallback': 'stixsans'}):
        for (x, y, lab, side) in st:
            ax.add_patch(Circle((x, y), .026, fc=PAPER, ec=INKC, lw=.7, zorder=5))
            ax.text(x, y + side*.070, lab, fontsize=7.0, family='Segoe Print', color=INKC, ha='center',
                    va='bottom' if side > 0 else 'top', rotation=rng.uniform(-3, 3), zorder=6)
        ax.text(.52, .30, 'start', fontsize=6.0, family='Segoe Print', color='#8d6a45', ha='center', va='top', rotation=-4, zorder=6)
        # the spot: a large treasure chest sunk at a slant; the red ring is inked over the earth and passes behind the chest
        CW, CL, CB, BAND = '#c29364', '#cf9f6e', '#7d6140', '#dcbd62'
        ang_ = np.deg2rad(-17); ca, sa = np.cos(ang_), np.sin(ang_); cx0, cy0 = X[0]+.022, X[1]+.006
        def Rt(pts):
            pts = np.atleast_2d(pts); return np.c_[cx0+ca*pts[:, 0]-sa*pts[:, 1], cy0+sa*pts[:, 0]+ca*pts[:, 1]]
        hw, bh, lh = .116, .047, .053
        # the earth that swallows its lower half, heaped where the chest went in
        gx_ = np.linspace(X[0]-.150, X[0]+.175, 100)
        gyy = X[1]-.004 + .004*np.sin(gx_*80) + .014*np.exp(-((gx_-(cx0-.095))/.026)**2) + .018*np.exp(-((gx_-(cx0+.10))/.028)**2)
        gyy = gyy - .030*(gx_-cx0)
        soil = np.r_[np.c_[gx_, gyy], [[gx_[-1], gyy[-1]-.035], [cx0+.08, X[1]-.072], [cx0-.09, X[1]-.066], [gx_[0], gyy[0]-.03]]]
        ax.add_patch(Polygon(soil, closed=True, fc=PAPER, ec='none', zorder=7.80))
        ax.add_patch(Polygon(soil, closed=True, fc='#cdb07c', alpha=.35, ec='none', zorder=7.81))
        ax.plot(gx_, gyy, c=CB, lw=.55, zorder=7.85)
        for xh in np.arange(gx_[0]+.03, gx_[-1]-.02, .028):
            yh = np.interp(xh, gx_, gyy)
            ax.plot([xh, xh-.011], [yh-.009, yh-.026], c=CB, lw=.3, alpha=.7, zorder=7.85)
        # red ring, inked on top of the earth
        th = np.linspace(.3, 2*np.pi+.75, 220); wob = 1+.035*np.sin(th*3)+.03*(th > 2*np.pi)
        ax.plot(RCX+RX_*wob*np.cos(th), RCY+RY_*wob*np.sin(th), c=RED, lw=1.2, zorder=8.4, solid_capstyle='round')
        # the chest, drawn only above ground and in front of the ring
        above = Polygon(np.r_[np.c_[gx_, gyy], [[gx_[-1], 1.2], [gx_[0], 1.2]]], closed=True, fc='none', ec='none', transform=ax.transData)
        arts = []
        arts.append(ax.add_patch(Polygon(Rt([(-hw, -bh), (-hw, bh), (hw, bh), (hw, -bh)]), closed=True, fc=CW, ec=CB, lw=.6, zorder=8.1, joinstyle='round')))
        lid = np.linspace(0, np.pi, 50)
        arts.append(ax.add_patch(Polygon(Rt(np.c_[-hw*np.cos(lid), bh+lh*np.sin(lid)]), closed=True, fc=CL, ec=CB, lw=.6, zorder=8.15, joinstyle='round')))
        for yy_ in (-bh*.35, bh*.35):
            arts += ax.plot(*Rt([(-hw+.005, yy_), (hw-.005, yy_)]).T, c=CB, lw=.35, zorder=8.16)
        for k in (.35, .7):
            arts += ax.plot(*Rt(np.c_[-hw*np.cos(lid), bh+lh*k*np.sin(lid)]).T, c=CB, lw=.3, alpha=.6, zorder=8.16)
        for xb in (-hw*.62, hw*.62):
            yl = bh+lh*np.sqrt(max(0, 1-(xb/hw)**2))
            arts += ax.plot(*Rt([(xb, -bh), (xb, yl)]).T, c=BAND, lw=1.4, zorder=8.2, solid_capstyle='butt')
        arts += ax.plot(*Rt([(-hw, bh), (hw, bh)]).T, c=BAND, lw=1.2, zorder=8.2)
        arts.append(ax.add_patch(Polygon(Rt([(-.017, bh-.024), (-.017, bh+.010), (.017, bh+.010), (.017, bh-.024)]), closed=True, fc=BAND, ec=CB, lw=.4, zorder=8.25)))
        arts += ax.plot(*Rt([(0, bh-.009)])[0], 'o', ms=1.1, c=CB, zorder=8.3)
        for art in arts: art.set_clip_path(above)
        ax.text(X[0], .590, 'KUN', fontsize=11.5, family='Segoe Print', weight='bold', color=RED, ha='center', va='bottom', zorder=7)
        ax.text(X[0], .215, 'certify / measure / abstain', fontsize=6.8, family='Segoe Print', color=INKC, ha='center', va='top', zorder=7)
    # a basketball on one side of KUN ...
    bx, by, r = X[0]-.33, .66, .072
    ax.add_patch(Circle((bx, by), r, fc='#eba46a', ec='#6b5236', lw=.6, zorder=7))
    ax.plot([bx, bx], [by-r, by+r], c='#6b5236', lw=.45, zorder=7.1); ax.plot([bx-r, bx+r], [by, by], c='#6b5236', lw=.45, zorder=7.1)
    for sgn in (1, -1):
        ax.add_patch(Arc((bx+sgn*1.35*r, by), 2.0*r, 2.0*r, theta1=(140 if sgn > 0 else -40), theta2=(220 if sgn > 0 else 40), ec='#6b5236', lw=.45, zorder=7.1))
    ax.add_patch(Ellipse((bx, by-r-.012), r*1.6, .014, fc='#8a6d45', alpha=.18, lw=0, zorder=6.9))
    # ... and a rooster on the other side, facing KUN
    rx0, ry0, sc = X[0]+.44, .585, .92
    def P(pts): return [(rx0+sc*x, ry0+sc*y) for x, y in pts]
    OL = '#6b5236'
    def shape(pts, fc, z, lw=.45, ec=OL, a=1):
        ax.add_patch(Polygon(P(pts), closed=True, fc=fc, ec=ec, lw=lw, zorder=z, joinstyle='round', alpha=a))
    def qb(p0, p1, p2, n=24):
        t = np.linspace(0, 1, n)[:, None]; p0, p1, p2 = map(np.array, (p0, p1, p2)); return list(map(tuple, (1-t)**2*p0+2*(1-t)*t*p1+t**2*p2))
    def crescent(a, b, c, wdt):
        outer = qb(a, b, c); inner = qb((a[0]+.006, a[1]-.004), (b[0]-wdt*.3, b[1]-wdt), (c[0]-wdt*.15, c[1]+wdt*.35)); return outer+inner[::-1]
    # tail: long sickles arching back over a fan of coverts
    for a, b, c, w_, col in [((.040, .020), (.105, .150), (.150, .040), .034, '#4f6a49'),
                             ((.045, .012), (.125, .120), (.155, -.005), .030, '#86a073'),
                             ((.042, .028), (.080, .160), (.128, .095), .026, '#5d7556'),
                             ((.045, .000), (.110, .080), (.135, -.030), .024, '#cf9466'),
                             ((.048, .030), (.070, .120), (.100, .125), .018, '#86a073')]:
        shape(crescent(a, b, c, w_), col, 7.0, lw=.35)
    # body: full breast forward, back sloping into the tail
    body = qb((-.060, .030), (-.075, -.030), (-.010, -.055)) + qb((-.010, -.055), (.050, -.060), (.068, -.010)) + qb((.068, -.010), (.060, .035), (.015, .040))
    shape(body, '#df9a70', 7.1, lw=.5)
    wing = qb((-.020, .010), (.010, .030), (.052, .000)) + qb((.052, .000), (.030, -.035), (-.012, -.020))
    shape(wing, '#bd7a55', 7.2, lw=.4)
    for k in range(3):
        ax.plot(*zip(*P(qb((.000+.012*k, -.004-.006*k), (.025+.008*k, -.012-.006*k), (.045, -.006-.008*k)))), c=OL, lw=.3, zorder=7.25)
    # golden hackles flowing from the head over the shoulders
    hack = qb((-.070, .098), (-.085, .045), (-.050, .018)) + qb((-.050, .018), (-.005, .020), (.012, .038)) + qb((.012, .038), (-.020, .075), (-.034, .118))
    shape(hack, '#f2c985', 7.3, lw=.45)
    for k in range(4):
        x_ = -.055+.012*k; ax.plot(*zip(*P([(x_, .085-.008*k), (x_+.006, .045-.004*k)])), c='#d4a052', lw=.35, zorder=7.32)
    # head, comb, beak, wattles, eye
    hc = (-.052, .118)
    ax.add_patch(Circle(P([hc])[0], .024*sc, fc='#e3a070', ec=OL, lw=.45, zorder=7.4))
    comb = [(-.074, .130)]
    for k, (xk, hk) in enumerate([(-.072, .156), (-.061, .172), (-.048, .176), (-.035, .168), (-.024, .150)]):
        comb += [(xk, hk), (xk+.006, hk-.016)]
    comb += [(-.024, .132), (-.050, .136)]
    shape(comb, '#e8776b', 7.35, lw=.4)
    shape(qb((-.072, .126), (-.090, .124), (-.098, .114)) + [(-.074, .110)], '#f5c76e', 7.45, lw=.35)
    shape(qb((-.072, .108), (-.082, .085), (-.068, .080)) + qb((-.068, .080), (-.058, .090), (-.062, .106)), '#e8776b', 7.42, lw=.35)
    ax.add_patch(Circle(P([(-.060, .123)])[0], .0062*sc, fc='#fbf3df', ec='none', zorder=7.5))
    ax.plot(*P([(-.0614, .1226)])[0], 'o', ms=.55, c='#3a2a1a', zorder=7.55)
    ax.text(rx0+.075, ry0-.135, 'est. 2½ years', fontsize=5.9, family='Segoe Print', color='#56402a', ha='center', va='top', rotation=-3, zorder=7)
    # legs: scaled shanks, three toes forward, one back, a spur
    LEG = '#e3bd62'
    for lx_ in (-.018, .016):
        ax.plot(*zip(*P([(lx_, -.050), (lx_-.004, -.100)])), c=LEG, lw=.95, zorder=6.95, solid_capstyle='round')
        fx_, fy_ = lx_-.004, -.100
        for dx_, dy_ in ((-.024, -.004), (-.020, -.010), (-.014, -.013), (.012, -.003)):
            ax.plot(*zip(*P([(fx_, fy_), (fx_+dx_, fy_+dy_)])), c=LEG, lw=.6, zorder=6.95, solid_capstyle='round')
        ax.plot(*zip(*P([(fx_+.002, fy_+.020), (fx_+.010, fy_+.024)])), c=LEG, lw=.5, zorder=6.95)
    ax.add_patch(Ellipse(P([(.0, -.116)])[0], .10, .012, fc='#8a6d45', alpha=.15, lw=0, zorder=6.9))
    return ax

# ------------------------------------------------------------------ teaser
# ------------------------------------------------------------------ Fig 1C: decision cells (Proposition 3, low-price regime)
CELL = dict(task='C07', model='gpt-6-luna', rep=1, lam=.01, R=.22)    # lam < 1/84: no ties, n* = smallest risk minimiser
def decision_cells(ax):
    sys.path.insert(0, str(ROOT)); import analysis.jige_deep_analysis as JD
    fx = {q['id']: q for q in JD.load(JD.DESIGN/'fixtures.json')['fixtures']}
    cc = next(q for q in JD.cohorts() if q['task_id'] == CELL['task'] and q['model'] == CELL['model'] and q['replicate'] == CELL['rep'])
    fx0 = fx[CELL['task']]; u = np.array(cc['speeds'])/fx0['v0']; _, Wn = JD.weights(fx0, cc['speeds'])
    def A(x, y):                       # set of optimal budgets A_lambda(f(theta)) at relative changes (x, y) of trigger and hardness
        lo, hi = JD.window(fx0, 'hardening', fx0['trigger']*(1+x), fx0['hardness']*(1+y))
        fl = ((u < lo) | (u > hi)).astype(float); Jn = Wn@fl+CELL['lam']*np.arange(8)
        return tuple(np.flatnonzero(Jn <= Jn.min()+1e-12)+1)
    assert [int(v) for v in ((u < JD.window(fx0, 'hardening')[0]) | (u > JD.window(fx0, 'hardening')[1]))] == \
           [o['primary']['loss'] for o in cc['outcomes']['hardening']], 'physics must reproduce the revealed outcomes'
    Rr = CELL['R']; X1 = .24; N = 261; g = np.linspace(-Rr, X1, N); gy = np.linspace(-.27, .27, N); X, Y = np.meshgrid(g, gy)
    AA = [[A(x, y) for x in g] for y in gy]
    assert all(len(v) == 1 for row in AA for v in row), 'ties would need overlapping cells'
    Lb = np.array([[v[0] for v in row] for row in AA]); ks = sorted(set(Lb.ravel()))
    fill = {1: ink(B, .17), 4: ink('#8e8f80', .22), 3: ink(G, .26), 2: ink(B, .30)}
    for k in ks:
        ax.contourf(X, Y, (Lb == k).astype(float), levels=[.5, 1.5], colors=[fill.get(k, ink(S, .5))], antialiased=True)
    for k in ks:
        ax.contour(X, Y, (Lb == k).astype(float), levels=[.5], colors=[ink(K, .75)], linewidths=.45)
    # two uncertainty sets, both containing the true world (origin): disks in relative-change units
    def disk_sets(cx, cy, r, m=90):
        sets = set()
        for rr in np.linspace(0, r, m//3):
            for th in np.linspace(0, 2*np.pi, m, endpoint=False):
                sets.add(A(cx+rr*np.cos(th), cy+rr*np.sin(th)))
        return sets
    other = np.c_[X[Lb != 4], Y[Lb != 4]]; dd = np.hypot(*other.T); nb = other[dd.argmin()]/dd.min()
    big = (-.0625, -.0167, .088); rs = .036; yc = .135
    xs_ = np.linspace(-.1, .22, 641); xb = next(x for x in xs_ if A(x, yc) != (4,))    # the C4|C3 edge at height yc
    sm = (xb+.004, yc, rs)
    Sb, Ss = disk_sets(*big), disk_sets(*sm)
    assert np.hypot(big[0], big[1]) < big[2], 'the certifying set contains the true world'
    assert np.hypot(sm[0]-big[0], sm[1]-big[1]) > big[2]+sm[2]+.02, 'the two sets are disjoint'
    assert Sb == {(4,)} and len(Ss) > 1, (Sb, Ss)
    print('decision cells: large set ->', Sb, ' small set ->', sorted(Ss), flush=True)
    def ball(cx, cy, r, col, ls, a):
        circ = Circle((cx, cy), r, fc=col, alpha=a, lw=0, zorder=4); ax.add_patch(circ)
        edge = Circle((cx, cy), r, fill=False, ec=col, lw=.75, ls=ls, zorder=6); ax.add_patch(edge)
        seams = [ax.plot([cx, cx], [cy-r, cy+r]), ax.plot([cx-r, cx+r], [cy, cy])]
        for sg in (1, -1):
            seams.append([ax.add_patch(Arc((cx+sg*1.62*r, cy), 2.5*r, 2.5*r, theta1=(180-62 if sg > 0 else -62), theta2=(180+62 if sg > 0 else 62), ec=col, lw=.3, alpha=.75, zorder=5))])
        for s_ in seams:
            for art in s_:
                art.set_clip_path(circ)
                if hasattr(art, 'set_color') and not isinstance(art, Arc): art.set_color(col); art.set_lw(.3); art.set_alpha(.75); art.set_zorder(5)
    ball(*big, G, '-', .20); ball(*sm, B, (0, (2.2, 1.4)), .20)
    ax.plot(0, 0, 'o', ms=1.2, c=K, zorder=7)
    # labels: each cell carries its optimal budget (positions checked against the computed cells)
    Ry = (Rr+X1)/2*1.25/1.074
    pos = {1: (-.160, .225), 4: (-.150, -.215), 3: (.135, -.125), 2: (.236, -.243)}
    for k in ks:
        corner = k == 2
        x_, y_ = pos[k]; hw_ = .038 if corner else 0
        assert all(A(x_+dx, y_) == (k,) for dx in (-2*hw_, -hw_, 0)), (k, x_, y_)   # whole label inside its cell
        ax.text(x_, y_, f'$n^{{*}}{{=}}\\,{k}$', fontsize=5.6 if corner else 6.3, color=K, ha='right' if corner else 'center', va='center', zorder=8)
    ax.text(big[0], big[1]+big[2]+.010, '$f(\\Theta(y))\\subseteq C_4$', fontsize=6.0, color='#7d6a40', ha='center', va='bottom', zorder=8)
    ax.text(sm[0], sm[1]+sm[2]+.010, '$A(y)=\\varnothing$', fontsize=6.0, color=B, ha='center', va='bottom', zorder=8,
            bbox=dict(fc=fill[4], ec='none', pad=.3, alpha=.0))
    ax.set(xlim=(-Rr, X1), ylim=(-Ry, Ry), xticks=[-.2, 0, .2], yticks=[-.2, 0, .2]); ax.set_aspect('equal', adjustable='box', anchor='SW')
    fmt = mpl.ticker.FuncFormatter(lambda v, _: '0' if abs(v) < 1e-9 else f'{v*100:+.0f}%'.replace('-', '−'))
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel('Trigger depth', labelpad=1); ax.set_ylabel('Hardness', labelpad=0)
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_lw(.5); sp.set_color(ink(K, .6))


def teaser():
    HF = 2.98
    f = plt.figure(figsize=(7.16, HF))
    treasure_scroll(f, 2.10/HF, .86/HF, 7.16)
    axs = [f.add_axes([x_, .40/HF, w_, 1.25/HF]) for x_, w_ in ((.062, .19), (.325, .175), (.575, .15), (.83, .12))]
    a, b, c, d = axs
    # A Peak: the same search, read by two verifiers
    p = load(WD/'peak.json'); m = np.array(p['mean'])
    a.plot(range(1, 17), m[0], c=B, lw=1.7, marker='o', markevery=[0, 15], ms=3.2)
    a.plot(range(1, 17), m[1], c=G, lw=1.5, ls='--', marker='D', markevery=[0, 15], ms=3)
    a.text(16.4, m[0][-1], '54.2%', fontsize=6.6, color=B, va='center')
    a.text(16.4, m[1][-1], '29.2%', fontsize=6.6, color=G, va='center')
    a.text(1.0, .43, '38.0%', fontsize=6.6, color=K, va='bottom', ha='center')
    a.text(8.5, .60, 'sparse verifier\n(100% accepted)', fontsize=6.2, color=B, ha='center', va='bottom', linespacing=.95)
    a.text(8.5, .21, 'pass bit restored', fontsize=6.2, color=G, ha='center', va='top')
    a.set(xlim=(.3, 19.5), ylim=(.1, .8), xticks=[1, 4, 8, 12, 16], yticks=[.2, .4, .6, .8], xlabel='Candidates compared')
    W.percent(a); tidy(a); a.set_ylabel('Violation rate', labelpad=1)
    # B Dusk
    s = load(WD/'spring.json'); u = np.array(s['curves']); dl = u[:, :, 3]-u[:, :, 0]; x = s['grid']
    b.axhspan(-2.6, 0, color=ink(B, .07), lw=0)
    for z in dl: b.plot(x, z, c=ink(B, .45) if z[-1] < 0 else ink(G, .7), lw=.55)
    b.fill_between(x, *s['ci95'], color=B, alpha=.14, lw=0)
    b.plot(x, dl.mean(0), c=K, lw=1.7, marker='s', ms=3)
    W.zero(b)
    b.text(1.6, .3, '+0.139 N', fontsize=6.6, color=K)
    b.text(25.3, dl.mean(0)[-1]-.2, '−0.717 N', fontsize=6.6, color=K, ha='right', va='top')
    b.text(16, .5, 'search raises load', fontsize=6.2, color=G, ha='center')
    b.text(13, -2.3, 'search lowers load', fontsize=6.2, color=B, ha='center')
    b.set(xlim=(0, 26), xticks=[1, 7, 13, 25], ylim=(-2.5, .75), xlabel='Late-contact stiffness ratio')
    b.set_ylabel('Effect of 1→4 candidates (N)', labelpad=1); tidy(b)
    # C decision cells of one real menu (energy-window physics, exact)
    decision_cells(c)
    # D frontier
    pr, z, _ = coupled()
    im = d.imshow(z, aspect='auto', origin='upper', cmap='cividis', vmin=0, vmax=1, extent=(pr[0]-.005, pr[-1]+.005, len(z)-.5, -.5))
    d.axvline(2/7, c=W.W, lw=.9, ls='--')
    cs = d.contour(pr, np.arange(len(z)), z, levels=[.5, .9], colors=[W.W], linewidths=.6)
    d.clabel(cs, fmt={.5: '50%', .9: '90%'}, fontsize=6, manual=[(.1, 6.75), (.17, 4.6)])
    d.text(.14, 7.95, 'nothing certified', fontsize=6, color=W.W, ha='center', va='center')
    d.set(yticks=range(len(z)), yticklabels=['¼', '½', '1', '2', '4', '8', '16', '32', 'no data'], xticks=[0, .1, .2, 2/7],
          xticklabels=['0', '.1', '.2', '2/7'], xlabel='Price per comparison $\\lambda$')
    d.set_ylabel('Reading width (×)', labelpad=1)
    cb = f.add_axes([.958, .40/HF, .008, 1.25/HF]); f.colorbar(im, cax=cb, ticks=[0, .5, 1]); cb.tick_params(labelsize=6, length=1.5)
    cb.set_yticklabels(['0', '50%', '100%'])
    for ax, L, t in zip(axs, 'ABCD', ['The Peak', 'The Dusk', 'Decision cells', 'KUN frontier']):
        bb = ax.get_position()
        letter(f, bb.x0-.045, 1.80/HF, L)
        f.text(bb.x0-.027, 1.80/HF, t, color=K, fontsize=8.2)
    save(f, 'fig1_teaser')

# ------------------------------------------------------------------ eight-route law
def route_law():
    sd = load(A/'support_decomposition.json'); rl = load(A/'route_law.json')['routes']
    f = plt.figure(figsize=(7.16, 2.55))
    a = f.add_axes([.065, .17, .27, .58]); b = f.add_axes([.415, .17, .22, .58])
    c = f.add_axes([.715, .17, .11, .55]); d = f.add_axes([.88, .17, .11, .55])
    # A: windows and menus for task E01, replicate 1
    t = 'E01'; fx = FX[t]; w = WIN[t]
    hl, hh = w['hardening']; cl = w['crush'][0]
    a.axvspan(cl, 1.45, color=ink(G, .16), lw=0, zorder=0)
    a.axvspan(hl, hh, color=ink(B, .30), lw=0, zorder=0)
    allc = cases()
    for i, r in enumerate(ROUTES):
        c1 = next(q for q in allc if q['model'] == r and q['task_id'] == t and q['replicate'] == 1)
        uu = np.array(c1['speeds'])/fx['v0']
        y = 7-i
        a.plot(uu, np.full(8, y), ls='', marker='|', ms=7, mew=1.0, c=RC[r])
        win = uu[c1['rank'][0]]
        a.plot(win, y, marker='v', ms=4.2, c=K, mec=W.W, mew=.3)
        a.text(.535, y, SHORT[r], fontsize=6.4, va='center', ha='left', color=RC[r])
        mark = '✓' if c1['reversal'] else '·'
        a.text(1.47, y, 'reverses' if c1['reversal'] else '—', fontsize=6.0, va='center', color=G if c1['reversal'] else W.M)
    a.axvline(fx['seat'], c=K, lw=.4, ls=':')
    a.text((hl+hh)/2, 7.75, 'both\npass', ha='center', fontsize=6.2, color=B, va='bottom', linespacing=.9, clip_on=False)
    a.text(1.25, 7.75, 'crush passes,\nhardening overloads', ha='center', fontsize=6.4, color=G, va='bottom', linespacing=.9, clip_on=False)
    a.text(cl-.012, 7.75, 'both fail\nto seat', ha='right', fontsize=6.4, color=W.M, va='bottom', linespacing=.9, clip_on=False)
    a.set(xlim=(.53, 1.62), ylim=(-.6, 7.6), yticks=[], xticks=[.6, .8, 1, 1.2, 1.4], xlabel='Command speed / reference')
    a.spines['left'].set_visible(False)
    # B: decomposition per route (all strata)
    for i, r in enumerate(ROUTES):
        rows = [q for q in sd['rows'] if q['model'] == r]; n = len(rows)
        fl = sum(q['winner_flips'] for q in rows); pp = sum(q['winner_flips'] and q['pass_where_winner_fails'] for q in rows)
        rv = sum(q['observed'] for q in rows)
        y = 7-i
        b.barh(y, fl/n, .62, color=ink(K, .18)); b.barh(y, pp/n, .62, color=ink(B, .45)); b.barh(y, rv/n, .62, color=G)
        b.text(rv/n+.008 if rv else .008, y, f'{rv}', va='center', fontsize=6.0, color=K)
    b.set(yticks=range(8)[::-1], yticklabels=[SHORT[r] for r in ROUTES], xlim=(0, .5), ylim=(-.6, 7.6), xticks=[0, .2, .4], xlabel='Fraction of menus')
    b.tick_params(axis='y', length=0)
    tidy(b, 'x'); W.percent_x = None
    b.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{round(100*v)}%'))
    # C, D: breadth law
    _, _, frc = coupled(); Jc = frc['prices'].index(0.045)
    for r in ROUTES: rl[r]['w32'] = frc['window'][r][7][Jc]
    for ax, key, lab in [(c, lambda q: q['mean_optimal_budget']['0.000'], 'Optimal budget $n^*$'),
                         (d, lambda q: q['w32'], 'Certified at 32×')]:
        for r in ROUTES:
            q = rl[r]; ax.plot(q['median_span'], key(q), marker=MK[r], ms=4.2, c=RC[r], mec=K, mew=.3, ls='')
        tidy(ax, 'both'); ax.set_xlabel('Menu span')
        ax.set_title(lab, fontsize=6.9, color=K, pad=3)
    c.set(xlim=(.05, .8), xticks=[.2, .5, .8], ylim=(1, 4.8), yticks=[1, 2, 3, 4])
    d.set(xlim=(.05, .8), xticks=[.2, .5, .8], ylim=(.35, .75), yticks=[.4, .5, .6, .7])
    for r in ('gpt-6-luna', 'claude-haiku-5-5'):
        c.annotate(SHORT[r], (rl[r]['median_span'], rl[r]['mean_optimal_budget']['0.000']), (-16, 5) if r == 'gpt-6-luna' else (-26, -9),
                   textcoords='offset points', fontsize=6.0, color=G)
    note(c, .04, .97, 'ρ = 0.90', sz=6.2); note(d, .96, .97, 'ρ = −0.87', sz=6.2, ha='right')
    W.fmt(c, 'x'); W.fmt(d, 'x'); W.fmt(d, 'y')
    # headings
    for ax, L, t_ in [(a, 'A', 'Candidate distributions'), (b, 'B', 'Two-sided support'), (c, 'C', 'The cost of breadth')]:
        bb = ax.get_position(); letter(f, bb.x0-.03, .93, L); f.text(bb.x0-.012, .93, t_, color=K, fontsize=8.0)
    # legend for B
    hs = [Rectangle((0, 0), 1, 1, color=x) for x in (ink(K, .18), ink(B, .45), G)]
    b.legend(hs, ['flip', '+ pass (ii)', '+ fail (iii)'], fontsize=6.0, frameon=False,
             loc='lower left', bbox_to_anchor=(-.03, 1.0), ncol=3, columnspacing=.7, handlelength=.8, handleheight=.8, handletextpad=.3, borderaxespad=0)
    save(f, 'fig5_route_law')

# ------------------------------------------------------------------ frontier
def frontier():
    pr, Z, fr = coupled(); prall = np.array(fr['prices']); J = int(np.argmin(abs(prall-.045)))
    f = plt.figure(figsize=(7.16, 2.2))
    a = f.add_axes([.07, .19, .25, .58]); b = f.add_axes([.415, .19, .25, .58]); c = f.add_axes([.75, .3, .23, .47])
    mult = [.25, .5, 1, 2, 4, 8, 16, 32]
    # A: certified exact vs reading width per route (lambda = 0.045)
    for r in ROUTES:
        z = np.array(fr['window'][r])[:8, J]
        a.plot(mult, z, c=G if r in BROAD else ink(K, .4), marker=MK[r], ms=2.6, lw=1.2 if r in BROAD else .7, mec=K, mew=.2, zorder=3 if r in BROAD else 2)
    a.set_xscale('log', base=2); a.set(xticks=mult, xticklabels=['¼', '½', '1', '2', '4', '8', '16', '32'], ylim=(.3, 1.02),
                                       xlabel='Reading width (× calibrated)'); tidy(a)
    a.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{round(100*v)}%'))
    zb = np.array(fr['box']['all'])[:8, J]; a.plot(mult, zb, c=K, lw=.9, ls=(0, (2.5, 1.5)), zorder=4)
    a.annotate('per-command\nboxes', (8, zb[5]), (1.0, .62), fontsize=6.0, va='center', linespacing=.9, arrowprops=dict(arrowstyle='-', lw=.5, color=K))
    note(a, .03, .06, '0 wrong certificates\n1,530 decisions × 8 widths', sz=6.2, va='bottom')
    zl = np.array(fr['window']['broad'])[7, J]; zn = np.array(fr['window']['narrow'])[7, J]
    a.text(40, zl, 'Luna,\nHaiku', fontsize=6.0, color=G, va='center', linespacing=.9); a.text(40, zn+.03, 'six\nnarrow', fontsize=6.0, color=ink(K, .55), va='center', linespacing=.9)
    a.set_xlim(.2, 60)
    # B: price dependence pooled, several widths
    for i, (m, ls) in enumerate([(1, '-'), (8, '--'), (32, ':')]):
        idx = mult.index(m)
        zz = Z[idx]; b.plot(pr, zz, c=[B, ink(B, .62), ink(B, .4)][i], ls=ls, lw=1.3)
        b.text(.004, zz[1]-.025, f'{m}×', color=[B, ink(B, .62), ink(B, .4)][i], fontsize=6.2, va='top')
    b.plot([0, 2/7, 2/7, .3], [0, 0, 1, 1], c=K, lw=1.0); b.text(.10, .03, 'no physical knowledge', fontsize=6.2, va='bottom')
    b.axvline(2/7, c=K, lw=.5, ls=(0, (2, 2))); b.text(2/7-.012, .5, '$\\lambda_0 = 2/7$', ha='right', fontsize=6.2, bbox=dict(fc='w', ec='none', pad=.4))
    b.axvline(.045, c=ink(K, .4), lw=.5); b.text(.05, .2, 'sealed\nprice', fontsize=6.0, color=W.M, linespacing=.9)
    b.set(xlim=(0, .3), ylim=(-.03, 1.03), xticks=[0, .1, .2, .3], xlabel='Price per comparison $\\lambda$'); tidy(b); W.fmt(b, 'x')
    b.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{round(100*v)}%'))
    # C: distribution of decision-sufficient width per route
    order = [.25, .5, 1, 2, 4, 8, 16, 32, None]
    cmap = mpl.colormaps['cividis']
    for i, r in enumerate(ROUTES):
        vals = [None if v['window'] in (None, 'none') else float(v['window']) for v in fr['coarsest'] if v['model'] == r]
        n = len(vals); left = 0
        for k, o in enumerate(order[::-1]):
            share = sum(1 for v in vals if v == o)/n
            col = 'w' if o is None else cmap(order.index(o)/7)
            c.barh(7-i, share, left=left, color=col, height=.7, lw=0, hatch='//////' if o is None else None, ec=ink(K, .5) if o is None else None); left += share
    c.set(yticks=range(8)[::-1], yticklabels=[SHORT[r] for r in ROUTES], xlim=(0, 1), xticks=[0, .5, 1])
    c.tick_params(axis='y', length=0)
    c.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{round(100*v)}%'))
    dc = ListedColormap([cmap(k/7) for k in range(8)]); sm = mpl.cm.ScalarMappable(cmap=dc, norm=BoundaryNorm(np.arange(-.5, 8), 8)); cb = f.add_axes([.75, .06, .23, .022])
    cbar = f.colorbar(sm, cax=cb, orientation='horizontal'); cbar.set_ticks(range(8)); cbar.set_ticklabels(['¼', '½', '1', '2', '4', '8', '16', '32×'])
    cb.tick_params(labelsize=6.0, length=1.2); f.text(.75, .125, 'coarsest sufficient width (hatched: none)', fontsize=6.0, color=W.M)
    for ax, L, t_ in [(a, 'A', 'The limits of precision'), (b, 'B', 'The price of knowledge'), (c, 'C', 'Sufficient resolution')]:
        bb = ax.get_position(); letter(f, bb.x0-.03, .885, L); f.text(bb.x0-.012, .885, t_, color=K, fontsize=8.0)
    save(f, 'fig6_frontier')

# ------------------------------------------------------------------ appendix grids
def grid_reversal():
    allc = cases(); tasks = [f'{p}{i:02d}' for p in 'NEXC' for i in range(1, (25 if p == 'N' else 9))]
    M = np.full((16, len(tasks)), -1.)
    for c in allc:
        i = ROUTES.index(c['model'])*2+c['replicate']-1; j = tasks.index(c['task_id'])
        fc = c['forecast']['calibrated']
        if c['reversal']: M[i, j] = 3 if fc else 2
        elif fc is None: M[i, j] = 1.5
        else: M[i, j] = 1 if any(c['arms'][d]['sign'] for d in ('hardening', 'crush')) else 0
    cols = ['w', ink(S, .9), ink(B, .45), ink(V, .6), ink(G, .55), G]
    cmap = ListedColormap(cols); norm = BoundaryNorm([-1.5, -.5, .5, 1.25, 1.75, 2.5, 3.5], cmap.N)
    f, ax = plt.subplots(figsize=(7.16, 2.7)); f.subplots_adjust(left=.07, right=.99, top=.80, bottom=.13)
    ax.imshow(M, aspect='auto', cmap=cmap, norm=norm, interpolation='none')
    for (i, j) in zip(*np.where((M == 1.5) | (M == 2))):
        ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fill=False, hatch='//////', ec=ink(K, .6), lw=0))
    for x in (23.5, 31.5, 39.5): ax.axvline(x, c=W.W, lw=1.6)
    for y in np.arange(1.5, 16, 2): ax.axhline(y, c=W.W, lw=.9)
    ax.set_yticks(np.arange(.5, 16, 2)); ax.set_yticklabels([SHORT[r] for r in ROUTES]); ax.tick_params(length=0)
    ax.set_xticks([11.5, 27.5, 35.5, 43.5]); ax.set_xticklabels(['natural N01–N24', 'support E01–E08', 'excluded X01–X08', 'critical C01–C08'])
    for s in ax.spines.values(): s.set_visible(False)
    labs = ['invalid reply', 'no strict effect', 'strict effect, no reversal', 'abstained', 'reversal, abstained', 'reversal, certified before rollout']
    hs = [Rectangle((0, 0), 1, 1, fc=c, ec=ink(K, .55) if k in (3, 4) else c, hatch='//////' if k in (3, 4) else None, lw=0) for k, c in enumerate(cols)]
    ax.legend(hs, labs, ncol=6, fontsize=6.0, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.02), handlelength=.9, columnspacing=1)
    save(f, 'figA1_reversal_grid')

def grid_windows():
    allc = cases(); tasks = [f'{p}{i:02d}' for p in 'NEXC' for i in range(1, (25 if p == 'N' else 9))]
    f, axs = plt.subplots(8, 6, figsize=(7.16, 8.35), sharex=True)
    f.subplots_adjust(left=.03, right=.995, top=.965, bottom=.045, hspace=.42, wspace=.08)
    for ax, t in zip(axs.ravel(), tasks):
        fx = FX[t]; w = WIN[t]; hl, hh = w['hardening']; cl = w['crush'][0]
        ax.axvspan(cl, w['crush'][1] or 1.5, color=ink(G, .18), lw=0, zorder=0); ax.axvspan(hl, hh, color=ink(B, .30), lw=0, zorder=0)
        for i, r in enumerate(ROUTES):
            for rep in (1, 2):
                q = [c for c in allc if c['model'] == r and c['task_id'] == t and c['replicate'] == rep]
                if not q: continue
                q = q[0]; uu = np.array(q['speeds'])/fx['v0']; y = 15.5-(2*i+rep-1)
                ax.plot(uu, np.full(8, y), ls='', marker='|', ms=2.2, mew=.55, c=RC[r])
                ax.plot(uu[q['rank'][0]], y, marker='o', ms=1.4, c=K)
                if q['reversal']: ax.plot(1.47, y, marker='<', ms=2.2, c=G)
        ax.set(xlim=(.62, 1.5), ylim=(-.5, 16), yticks=[])
        ax.set_title(t, fontsize=6.4, pad=1.5, color=K, loc='left')
        for s in ('left',): ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=6.0, length=1.4)
    for ax in axs[-1]: ax.set_xticks([.8, 1, 1.2, 1.4]); ax.set_xticklabels(['.8', '1', '1.2', '1.4'])
    f.text(.5, .012, 'Command speed / reference speed (blue: hardening pass window; gold: crush pass region; ● winner; ◀ reversal)', ha='center', fontsize=6.8)
    f.text(.03, .982, 'Rows within each panel: Luna, Terra, Sol, Astra, Haiku, Sonnet, Opus, Fable (two sessions each, top to bottom)', fontsize=6.8, color=W.M)
    save(f, 'figA2_window_atlas')

def grid_precision():
    _, _, FCd = coupled(); cs = cases(); role = {c['slot_id']: c['role'] for c in cs}
    roles = ['natural', 'reversal_support', 'excluded', 'critical']; mult = ['0.25', '0.5', '1', '2', '4', '8', '16', '32']
    f, axs = plt.subplots(2, 4, figsize=(7.16, 3.1)); f.subplots_adjust(left=.075, right=.93, top=.9, bottom=.12, hspace=.55, wspace=.12)
    cert = {}
    # recompute per-menu certification at each width from per_menu flags in coarsest table
    for v in FCd['coarsest']:
        cw = None if v['window'] in (None, 'none') else float(v['window'])
        cert.setdefault((v['model'], role[v['slot']]), []).append(cw)
    order = [.25, .5, 1, 2, 4, 8, 16, 32]
    for ax, r in zip(axs.ravel(), ROUTES):
        Z = np.array([[np.mean([(c is not None and c >= m) for c in cert[(r, ro)]]) for m in order] for ro in roles])
        im = ax.imshow(Z, cmap='cividis', vmin=0, vmax=1, aspect='auto')
        for i in range(4):
            for j in range(8): ax.text(j, i, '' if round(100*Z[i, j]) == 100 else f'{round(100*Z[i,j])}', ha='center', va='center', fontsize=6.0, color='w' if Z[i, j] < .55 else K)
        ax.set_title(SHORT[r], fontsize=7.2, pad=2, color=K)
        ax.set_xticks(range(8)); ax.set_xticklabels(['¼', '½', '1', '2', '4', '8', '16', '32'], fontsize=6)
        ax.set_yticks(range(4)); ax.set_yticklabels(['N', 'E', 'X', 'C'] if ax in axs[:, 0] else [], fontsize=6)
        ax.tick_params(length=0)
    cb = f.add_axes([.945, .12, .012, .78]); cbar = f.colorbar(im, cax=cb, ticks=[0, .5, 1]); cb.tick_params(labelsize=6); cbar.set_ticklabels(['0%', '50%', '100%'])
    f.text(.5, .025, 'Reading width (× calibrated, nested cells); cell = % of budget decisions certified exactly by window-coupled KUN ($\\lambda$ = 0.045)', ha='center', fontsize=6.6)
    save(f, 'figA3_precision_grid')

def grid_price():
    PS = load(A/'price_sweep.json'); pr = np.array([float(x) for x in PS['prices']])
    f, axs = plt.subplots(2, 4, figsize=(7.16, 3.0), sharex=True, sharey=True)
    f.subplots_adjust(left=.07, right=.9, top=.9, bottom=.14, hspace=.35, wspace=.1)
    cmap = mpl.colormaps['cividis']
    for ax, r in zip(axs.ravel(), ROUTES):
        d = PS['by_model'][r]; keys = sorted(d, key=float)
        share = np.array([[d[k].get(f'opt_{n}', 0)/d[k]['comparisons'] for k in keys] for n in range(1, 9)])
        ax.stackplot([float(k) for k in keys], share, colors=[cmap(i/7) for i in range(8)], lw=0)
        ax.axvline(.045, c=W.W, lw=.7, ls='--'); ax.set_title(SHORT[r], fontsize=7.2, pad=2, color=K)
        ax.set(xlim=(0, .2), ylim=(0, 1), xticks=[0, .1, .2], yticks=[0, .5, 1]); W.fmt(ax, 'x')
    dc = ListedColormap([cmap(i/7) for i in range(8)]); sm = mpl.cm.ScalarMappable(cmap=dc, norm=BoundaryNorm(np.arange(.5, 9), 8)); cb = f.add_axes([.915, .14, .012, .76])
    cbar = f.colorbar(sm, cax=cb, ticks=range(1, 9)); cb.tick_params(labelsize=6); cb.set_title('$n^*$', fontsize=6.5)
    f.text(.48, .025, 'Price per comparison $\\lambda$ (dashed: 0.045); area = share of menu–receiver pairs whose revealed optimum is $n^*$', ha='center', fontsize=6.6)
    save(f, 'figA4_price_grid')

def scatter_theorem():
    sd = load(A/'support_decomposition.json')['rows']
    f, axs = plt.subplots(1, 2, figsize=(7.16, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15]))
    f.subplots_adjust(left=.07, right=.99, top=.84, bottom=.16, wspace=.3)
    a, b = axs
    from collections import Counter as _C
    cl = {0: ink(K, .3), 1: ink(B, .6), 2: G}
    cnt = _C((round(q['D_hardening'], 3), round(q['D_crush'], 3), 2 if q['observed'] else (1 if q['winner_flips'] else 0)) for q in sd)
    for (x_, y_, k), n_ in sorted(cnt.items(), key=lambda t: -t[1]):
        a.scatter(x_, y_, s=6+5*n_**.8, c=[cl[k]], alpha=.75, lw=.3, edgecolors=W.W, marker='o' if k < 2 else 'D', zorder=2+k)
    for n_ in (1, 10, 50): a.scatter([], [], s=6+5*n_**.8, c=[ink(K, .3)], label=f'{n_}')
    a.legend(title='menus', fontsize=6, title_fontsize=6, frameon=False, loc='upper left', bbox_to_anchor=(.03, .97), ncol=3, columnspacing=1.2, borderpad=0)
    for v in (-.1, .1): a.axhline(v, c=K, lw=.4, ls=':'); a.axvline(v, c=K, lw=.4, ls=':')
    a.set(xlim=(-1.02, 1.02), ylim=(-1.02, 1.02), xticks=[-1, -.5, 0, .5, 1], yticks=[-1, -.5, 0, .5, 1], xlabel='$D$ under hardening (full − single draw)', ylabel='$D$ under crush'); tidy(a, 'both'); W.fmt(a, 'x'); W.fmt(a, 'y')
    note(a, .97, .40, 'search hurts here,\nhelps there', ha='right', sz=6.2, c=W.M); note(a, .03, .62, 'helps here,\nhurts there', sz=6.2, c=W.M, va='bottom')
    a.set_title('All 765 menus', fontsize=7.6, pad=3)
    # B: cross-tab theorem antecedents vs observed per stratum
    roles = ['natural', 'reversal_support', 'excluded', 'critical']; names = ['natural', 'support', 'excluded', 'critical']
    cats = [('no winner flip', lambda q: not q['winner_flips']), ('flip, one-sided', lambda q: q['winner_flips'] and not q['observed']),
            ('flip, two-sided', lambda q: q['observed'])]
    cols = [ink(K, .2), ink(B, .5), G]; x = np.arange(4); left = np.zeros(4)
    for (lab, fn), col in zip(cats, cols):
        v = np.array([sum(fn(q) for q in sd if q['role'] == r) for r in roles])
        b.barh(x, v, left=left, color=col, height=.62, label=lab)
        for i in range(4):
            if v[i] > 12: b.text(left[i]+v[i]/2, x[i], str(v[i]), ha='center', va='center', fontsize=6, color='w' if col != cols[0] else K)
        left += v
    b.set(yticks=x, yticklabels=names, xlabel='Menus'); b.invert_yaxis(); b.tick_params(axis='y', length=0); tidy(b, 'x')
    b.legend(fontsize=6, frameon=False, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0))
    b.set_title('Support class by stratum', fontsize=7.6, pad=14)
    save(f, 'figA5_support_scatter')

# ------------------------------------------------------------------ Fig 2 (restyled from the workshop sources)
def peakdusk():
    import inspect
    ns = dict(W.__dict__); ns['save'] = save; ns['V'] = B
    src = inspect.getsource(W.strip).replace('chr(65+i)', 'chr(LETTER0+i)').replace("color=V,weight='normal',fontsize=8.55", "color=K,weight='normal',fontsize=7.8")
    pk = inspect.getsource(W.peak)
    for a, b in [("for k,col,m,ls in [(0,G,'s','-'),(1,V,'D','--')]", "for k,col,m,ls in [(0,B,'o','-'),(1,G,'D','--')]"),
                 ("d.plot(z[0],i,'s',c=G,ms=3.88)", "d.plot(z[0],i,'o',c=B,ms=3.6)"), ("d.plot(z[1],i,'D',c=V,ms=3.5)", "d.plot(z[1],i,'D',c=G,ms=3.5)"),
                 ("mfc=W,mec=V,ms=3.79", "mfc=W,mec=G,ms=3.79")]:
        assert a in pk, a; pk = pk.replace(a, b)
    dk = inspect.getsource(W.dusk)
    for a, b in [("for k,co,ls in [(0,G,'-'),(1,V,'--')]", "for k,co,ls in [(0,B,'-'),(1,G,'--')]"),
                 ("note(c,.96,.34,'Geometry',G,ha='right');note(c,.96,.86,'Gated',V,ha='right')", "note(c,.96,.34,'Geometry',B,ha='right');note(c,.96,.86,'Gated',G,ha='right')")]:
        assert a in dk, a; dk = dk.replace(a, b)
    exec(src, ns); exec(inspect.getsource(W.four), ns); exec(pk, ns); exec(dk, ns)
    ns['LETTER0'] = 65; ns['peak']()
    ns['LETTER0'] = 69; ns['dusk']()
    rv = inspect.getsource(W.reversal).replace("(-.16,z['certified_bracket'],V)", "(-.16,z['certified_bracket'],ink(K,.5))")
    exec(rv, ns); ns['LETTER0'] = 65; ns['reversal']()
    sys.path.insert(0, str(Path(W.__file__).parent)); import decisions as DC
    exec(inspect.getsource(DC.cam), ns); ns['cam']()

if __name__ == '__main__':
    which = sys.argv[1:] or ['teaser', 'route_law', 'frontier', 'grid_reversal', 'grid_windows', 'grid_precision', 'grid_price', 'scatter_theorem']
    for w in which: globals()[w]()
