"""
Image a BH and its surroundings at one redshift from load_BH_environment.py's file (run that
first with the same --run, --z and --bh-id; submit_BH_environment.sh runs both), to see why
the BH's host subhalo has the stars it has, e.g. none.

The region is a cube around the centre load_BH_environment.py chose, projected along the axis
not in proj. Top row: DM surface density | gas surface density | mass-weighted gas temperature |
SFR surface density. Bottom row:
  - the DM particles and gas cells, coloured by the structure they belong to
  - the star particles, coloured the same way, over the gas (wind particles as x)
  - a zoom on the BH: gas surface density with the stars, the BH's kernel BH_Hsml (solid circle)
    and accretion radius SinkKernelRadius (dash-dot circle, ff and modff runs only)
Right: the numbers from load_BH_environment.summary().

Structures: the BH's host subhalo, the other subhalos of its FoF group, the group's fuzz (in the
group, in no subhalo), and everything outside the group (other groups and no group).
On the maps: the BH (large star) and the other BHs (small stars), the host subhalo's centre
(diamond) and half-mass radius (dotted circle), the host FoF group's centre (filled plus) and
R_200 (dashed circle), and the centres of the other subhalos (filled circle: has stars; open
circle: has none).

Nothing is read from the simulation here. Saves
Plots/Referee_plots/BH_environment/{run}_z{z}.png, named like the data file.

Usage (on a compute node; see submit_BH_environment.sh):
    python plot_BH_environment.py --run Constrained/lenient/FF_constrained_AGN_stellar_lenient_correctd --z 10
"""
import os

import numpy as np

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from load_BH_environment import parse_args, resolve_run, data_file, read, summary

# -------------------------------------------------------
# Plot settings (the region's size and centre are set in load_BH_environment.py)
# -------------------------------------------------------

proj = (0, 1)           # Axes in the plane of the image (0 = x, 1 = y, 2 = z)
nbins = 128             # Pixels per side of the region's maps
zoom_nbins = 96         # Pixels per side of the zoom
zoom_half_width = None  # Half-width of the zoom [physical kpc]; None = max(4 h_BH, 2 R_acc)
dyn_range = 1e4         # Dynamic range of the surface density colour scales
max_points = 300000     # Most DM + gas points drawn in the structure panel (randomly picked)

# The structure tags of load_BH_environment.py (0-4) folded into four groups. Their colours are
# the first three categorical slots of the dataviz reference palette (validated for scatter
# plots) and a neutral grey for "outside"; the star markers differ in shape too
fold = np.array([0, 1, 2, 3, 3])
fold_labels = ["host subhalo", "other subhalos of the host FoF", "host FoF fuzz", "outside the host FoF"]
fold_colors = ["#257de0", "#f47230", "#00b894", "#9c9c9c"]
fold_markers = ["o", "s", "^", "v"]

# -------------------------------------------------------

RepoDir = os.path.dirname(os.path.abspath(__file__))
outdir = os.path.join(RepoDir, "Plots", "Referee_plots", "BH_environment")

# -------------------------------------------------------
# Maps
# -------------------------------------------------------

def project(rel, weights, xedges, yedges):
    """Sum of weights in each pixel of the projection (rows = y)."""
    xi, yi = proj
    return np.histogram2d(rel[:, xi], rel[:, yi], bins=(xedges, yedges), weights=weights)[0].T

def log_limits(m, dyn):
    """Colour scale limits of the positive pixels of m, None if there are none."""
    pos = m[np.isfinite(m) & (m > 0)]
    if len(pos) == 0:
        return None
    vmax = pos.max()
    vmin = pos.min() if dyn is None else max(pos.min(), vmax / dyn)
    return (vmin if vmin < vmax else vmax / 10), vmax

def show(fig, ax, xedges, yedges, m, cmap, label, dyn=dyn_range, bad=None, empty="none in the region"):
    """Log colour map of m, empty (masked) pixels in bad (default: the colour map's lowest colour)."""
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(cm(0.0) if bad is None else bad)
    lims = log_limits(m, dyn)
    if lims is None:
        ax.set_facecolor(cm(0.0) if bad is None else bad)
        ax.text(0.5, 0.5, empty, transform=ax.transAxes, ha='center', va='center', fontsize=14,
                color='white' if bad is None else 'black')
        return
    im = ax.pcolormesh(xedges, yedges, np.ma.masked_where(~(m > 0), m), norm=LogNorm(*lims), cmap=cm, rasterized=True)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(label, size=13)

def grey_background(ax, xedges, yedges, m):
    """Gas surface density in light greys, behind the star particles."""
    lims = log_limits(m, dyn_range)
    if lims is not None:
        ax.pcolormesh(xedges, yedges, np.ma.masked_where(~(m > 0), m), norm=LogNorm(*lims), cmap='Greys',
                      alpha=0.5, rasterized=True)

# -------------------------------------------------------
# Markers of the BH and the structures around it
# -------------------------------------------------------

def overlay(ax, data, ink):
    """BHs, host subhalo and FoF group, and the other subhalos' centres, in ink (white on dark maps,
    black on light ones)."""
    xi, yi = proj
    d, sb, bhs = data['diag'], data['subhalos'], data['bhs']
    edge = 'black' if ink == 'white' else 'white'

    other = sb['index'] != d['s']
    has_stars = sb['mass_type'][:, 4] > 0
    ax.scatter(sb['rel'][other & has_stars, xi], sb['rel'][other & has_stars, yi], s=30, marker='o',
               facecolors=ink, edgecolors=ink, linewidths=1.0, zorder=4)
    ax.scatter(sb['rel'][other & ~has_stars, xi], sb['rel'][other & ~has_stars, yi], s=30, marker='o',
               facecolors='none', edgecolors=ink, linewidths=1.0, zorder=4)

    if d['g'] >= 0:
        c = d['grp_rel']
        if np.isfinite(d['grp_R200']):
            ax.add_patch(Circle((c[xi], c[yi]), d['grp_R200'], fill=False, linestyle='--', linewidth=1.3,
                                edgecolor=ink, zorder=4))
        ax.scatter(c[xi], c[yi], marker='P', s=110, facecolors=ink, edgecolors=edge, linewidths=0.8, zorder=5)

    if d['s'] >= 0:
        c = d['sub_rel']
        if np.isfinite(d['sub_halfmass']):
            ax.add_patch(Circle((c[xi], c[yi]), d['sub_halfmass'], fill=False, linestyle=':', linewidth=1.6,
                                edgecolor=ink, zorder=4))
        ax.scatter(c[xi], c[yi], marker='D', s=60, facecolors=ink, edgecolors=edge, linewidths=0.8, zorder=5)

    rest = ~bhs['target'].astype(bool)
    ax.scatter(bhs['rel'][rest, xi], bhs['rel'][rest, yi], marker='*', s=90, facecolors='white',
               edgecolors='black', linewidths=0.6, zorder=6)
    b = d['bh_rel']
    ax.scatter(b[xi], b[yi], marker='*', s=320, facecolors='white', edgecolors='black', linewidths=1.2, zorder=7)

def marker_legend():
    grey = '0.45'
    return [
        Line2D([], [], marker='*', ls='none', ms=16, mfc='white', mec='black', label='BH'),
        Line2D([], [], marker='*', ls='none', ms=9, mfc='white', mec='black', label='other BHs'),
        Line2D([], [], marker='D', ls='none', ms=7, mfc=grey, mec='black', label='host subhalo centre'),
        Line2D([], [], ls=':', lw=1.6, color=grey, label='host subhalo half-mass radius'),
        Line2D([], [], marker='P', ls='none', ms=10, mfc=grey, mec='black', label='host FoF group centre'),
        Line2D([], [], ls='--', lw=1.3, color=grey, label=r'host FoF group $R_{200}$'),
        Line2D([], [], marker='o', ls='none', ms=6, mfc=grey, mec=grey, label='other subhalo, has stars'),
        Line2D([], [], marker='o', ls='none', ms=6, mfc='none', mec=grey, label='other subhalo, no stars'),
        Line2D([], [], ls='-', lw=1.5, color=grey, label=r'BH kernel $h_{\rm BH}$ (zoom)'),
        Line2D([], [], ls='-.', lw=1.5, color=grey, label=r'accretion radius $R_{\rm acc}$ (zoom)'),
    ]

# -------------------------------------------------------
# Figure
# -------------------------------------------------------

def plot(data, outname):

    a, d = data['attrs'], data['diag']
    gas, dm, st = data['gas'], data['dm'], data['stars']
    xi, yi = proj
    xlabel, ylabel = rf'$\Delta {"xyz"[xi]}~[\rm kpc]$', rf'$\Delta {"xyz"[yi]}~[\rm kpc]$'

    hw = float(a['half_width'])
    edges = np.linspace(-hw, hw, nbins + 1)
    area = (edges[1] - edges[0])**2

    fig = plt.figure(figsize=(31, 13))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.3], wspace=0.3, hspace=0.25)
    axs = [[fig.add_subplot(gs[i, j]) for j in range(4)] for i in range(2)]
    ax_text = fig.add_subplot(gs[:, 4])
    ax_text.axis('off')

    fig.suptitle(f"{a['run']}:  BH {d['bh_id']} at z = {float(a['z']):.2f} (snapshot {a['snap']}), "
                 f"region centred on the {a['center_on']}", size=19)

    # ---- Top row: the region's DM, gas, temperature and star formation ----
    gas_sigma = project(gas['rel'], gas['mass'], edges, edges) / area

    show(fig, axs[0][0], edges, edges, project(dm['rel'], dm['mass'], edges, edges) / area, 'magma',
         r'$\Sigma_{\rm DM}~[M_\odot\,{\rm kpc}^{-2}]$')
    axs[0][0].set_title('Dark matter', size=16)

    show(fig, axs[0][1], edges, edges, gas_sigma, 'viridis', r'$\Sigma_{\rm gas}~[M_\odot\,{\rm kpc}^{-2}]$')
    axs[0][1].set_title('Gas', size=16)

    mT = project(gas['rel'], gas['mass'] * gas['T'], edges, edges)
    m = project(gas['rel'], gas['mass'], edges, edges)
    T = np.divide(mT, m, out=np.full_like(m, np.nan), where=m > 0)
    show(fig, axs[0][2], edges, edges, T, 'inferno', r'$\langle T \rangle_{\rm mass}~[{\rm K}]$', dyn=None, bad='0.8')
    axs[0][2].set_title('Gas temperature (no gas: grey)', size=16)

    show(fig, axs[0][3], edges, edges, project(gas['rel'], gas['sfr'], edges, edges) / area, 'plasma',
         r'$\Sigma_{\rm SFR}~[M_\odot\,{\rm yr}^{-1}\,{\rm kpc}^{-2}]$', empty="no star-forming gas in the region")
    axs[0][3].set_title('Star-forming gas', size=16)

    for ax in axs[0]:
        overlay(ax, data, 'white')

    # ---- Bottom left: which structure the DM and gas belong to ----
    ax = axs[1][0]
    rel = np.concatenate([dm['rel'], gas['rel']])
    group = fold[np.concatenate([dm['tag'], gas['tag']]).astype(int)]
    counts = np.bincount(group, minlength=len(fold_labels))
    if len(rel) > max_points:
        pick = np.random.default_rng(0).choice(len(rel), max_points, replace=False)
        rel, group = rel[pick], group[pick]
    for f in reversed(range(len(fold_labels))): # Host on top
        sel = group == f
        ax.scatter(rel[sel, xi], rel[sel, yi], s=1.5, color=fold_colors[f], linewidths=0, rasterized=True)
    overlay(ax, data, 'black')
    ax.legend(handles=[Line2D([], [], marker='o', ls='none', ms=7, mfc=fold_colors[f], mec='none',
                              label=f"{fold_labels[f]} ({counts[f]})") for f in range(len(fold_labels))],
              fontsize=11, loc='upper left', framealpha=0.85)
    ax.set_title('DM and gas by structure (counts)', size=16)

    # ---- Bottom middle: the stars by structure, over the gas ----
    ax = axs[1][1]
    grey_background(ax, edges, edges, gas_sigma)
    star = ~st['wind'].astype(bool)
    star_group = fold[st['tag'].astype(int)]
    handles = []
    for f in reversed(range(len(fold_labels))):
        sel = star & (star_group == f)
        ax.scatter(st['rel'][sel, xi], st['rel'][sel, yi], s=22, marker=fold_markers[f], color=fold_colors[f],
                   edgecolors='black', linewidths=0.3, zorder=3)
    for f in range(len(fold_labels)):
        handles.append(Line2D([], [], marker=fold_markers[f], ls='none', ms=7, mfc=fold_colors[f], mec='black',
                              mew=0.3, label=f"{fold_labels[f]} ({np.sum(star & (star_group == f))})"))
    wind = ~star
    ax.scatter(st['rel'][wind, xi], st['rel'][wind, yi], s=14, marker='x', color='black', linewidths=0.8, zorder=3)
    handles.append(Line2D([], [], marker='x', ls='none', ms=6, color='black', label=f"wind particles ({np.sum(wind)})"))
    overlay(ax, data, 'black')
    ax.legend(handles=handles, fontsize=11, loc='upper left', framealpha=0.85)
    if not np.any(star):
        ax.text(0.5, 0.5, "no star particles in the region", transform=ax.transAxes, ha='center', va='center', fontsize=14)
    ax.set_title('Star particles by structure (counts)', size=16)

    for ax in axs[0] + axs[1][:2]:
        ax.set_xlim(-hw, hw)
        ax.set_ylim(-hw, hw)
        ax.set_aspect('equal')
        ax.set_xlabel(xlabel, size=15)
        ax.set_ylabel(ylabel, size=15)

    # ---- Bottom right: zoom on the BH ----
    ax = axs[1][2]
    b = d['bh_rel']
    if zoom_half_width is not None:
        zhw = zoom_half_width
    else:
        zhw = max(4 * d['bh_hsml'], 2 * d['bh_rsink'] if np.isfinite(d['bh_rsink']) else 0)
    zhw = min(zhw, hw)
    zx = np.linspace(b[xi] - zhw, b[xi] + zhw, zoom_nbins + 1)
    zy = np.linspace(b[yi] - zhw, b[yi] + zhw, zoom_nbins + 1)
    near = np.all(np.abs(gas['rel'] - b) < zhw, axis=1) # Same depth as width
    show(fig, ax, zx, zy, project(gas['rel'][near], gas['mass'][near], zx, zy) / ((zx[1] - zx[0]) * (zy[1] - zy[0])),
         'viridis', r'$\Sigma_{\rm gas}~[M_\odot\,{\rm kpc}^{-2}]$')
    near = star & np.all(np.abs(st['rel'] - b) < zhw, axis=1)
    for f in reversed(range(len(fold_labels))):
        sel = near & (star_group == f)
        ax.scatter(st['rel'][sel, xi], st['rel'][sel, yi], s=40, marker=fold_markers[f], color=fold_colors[f],
                   edgecolors='white', linewidths=0.6, zorder=3)
    ax.add_patch(Circle((b[xi], b[yi]), d['bh_hsml'], fill=False, linestyle='-', linewidth=1.5, edgecolor='white', zorder=6))
    if np.isfinite(d['bh_rsink']):
        ax.add_patch(Circle((b[xi], b[yi]), d['bh_rsink'], fill=False, linestyle='-.', linewidth=1.5, edgecolor='white', zorder=6))
    overlay(ax, data, 'white')
    ax.set_xlim(zx[0], zx[-1])
    ax.set_ylim(zy[0], zy[-1])
    ax.set_aspect('equal')
    ax.set_xlabel(xlabel, size=15)
    ax.set_ylabel(ylabel, size=15)
    ax.set_title(rf'Zoom on the BH ($\pm${zhw:.2g} kpc), gas and stars', size=16)

    # ---- Bottom row, fourth panel: legend of the markers ----
    axs[1][3].axis('off')
    axs[1][3].legend(handles=marker_legend(), fontsize=13, loc='center', frameon=False)

    # ---- Right: the numbers ----
    ax_text.text(0.0, 1.0, "\n".join(summary(d)), transform=ax_text.transAxes, ha='left', va='top',
                 family='monospace', fontsize=11.5, linespacing=1.35)

    fig.savefig(outname, bbox_inches='tight', dpi=150)
    plt.close(fig)

# -------------------------------------------------------
# Run
# -------------------------------------------------------

if __name__ == "__main__":

    args = parse_args("Image a BH and its surroundings at one redshift, from load_BH_environment.py's data.").parse_args()

    label = resolve_run(args.run)[1]
    fname = data_file(label, args.z, args.bh_id)
    if not os.path.isfile(fname):
        raise SystemExit(f"No {fname}: run load_BH_environment.py with the same arguments first!")

    data = read(fname)

    os.makedirs(outdir, exist_ok=True)
    outname = os.path.join(outdir, os.path.basename(fname).replace(".hdf5", ".png"))

    print(f"### Plotting {fname}", flush = True)
    plot(data, outname)
    print(f"### Saved {outname}", flush = True)
