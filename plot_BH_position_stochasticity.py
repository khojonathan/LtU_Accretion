"""
Plot how much the BH positions change between runs that differ only in Arepo's random seed,
from the data load_BH_position_stochasticity.py saved (it describes the runs and the figure).

Nothing is read from the snapshots here: run load_BH_position_stochasticity.py on the family
first (submit_load_BH_position_stochasticity.sh), which saves
output/BH_position_stochasticity_{family}.pkl, {family} being the common start of the run names
(the base run's name for a run and its _random copies).

Saves Plots/Referee_plots/BH_stochasticity/{family}_BH_positions.png.

Usage (see submit_BH_position_stochasticity.sh):
    python plot_BH_position_stochasticity.py --families FF_constrained_noAGN_fewseeds_stellar_correctd \
        Bondi_constrained_AGN_stellar_SM5_LW300
    python plot_BH_position_stochasticity.py --families FF_constrained_noAGN_fewseeds_stellar_correctd \
        --labels base "seed 1234" "seed 1235"
"""
import argparse
import os
import pickle

import numpy as np

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from load_BH_position_stochasticity import proj, cache_file

# -------------------------------------------------------
# Settings
# -------------------------------------------------------

offset_floor = 1e-3  # Offsets of exactly 0 (BH = the group's potential minimum) are drawn here [kpc]

# Categorical colours in fixed order (one per run) and a marker per run, so runs can be told
# apart without colour
COLORS  = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

RepoDir = os.path.dirname(os.path.abspath(__file__))
plotdir = os.path.join(RepoDir, "Plots", "Referee_plots", "BH_stochasticity")

# -------------------------------------------------------
# Figure
# -------------------------------------------------------

def plot_figure(data, outname):

    runs, tracks, maps = data["runs"], data["tracks"], data["maps"]
    n = len(maps)
    xi, yi = proj

    fig = plt.figure(figsize=(4.3 * n + 1.5, 10))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 0.85], hspace=0.32)
    axs_map = outer[0].subgridspec(1, n, wspace=0.25).subplots(squeeze=False)[0]
    axs_bot = outer[1].subgridspec(1, 2, wspace=0.25).subplots()

    # Same grey scale in every map
    filled = np.concatenate([m["sigma"][m["sigma"] > 0] for m in maps])
    vmax = filled.max()
    norm = LogNorm(vmin=max(filled.min(), vmax * 1e-4), vmax=vmax)
    cmap = plt.get_cmap('Greys').copy()
    cmap.set_bad(cmap(0.0))

    # ======= Maps =======

    for ax, m in zip(axs_map, maps):
        im = ax.pcolormesh(m["edges"], m["edges"], np.ma.masked_equal(m["sigma"], 0), norm=norm, cmap=cmap, rasterized=True)

        if np.isfinite(m["R200"]):
            ax.add_patch(Circle((0, 0), m["R200"], fill=False, ls='--', lw=1.2, edgecolor='#555555'))
        ax.plot(0, 0, marker='+', ms=14, mew=1.5, color='k', zorder=2)

        for i, (run, r) in enumerate(zip(runs, m["runs"])):
            if len(r["M"]) == 0:
                continue
            others = np.arange(len(r["M"])) != r["k"]
            ax.scatter(r["rel"][others, xi], r["rel"][others, yi], s=28, marker=MARKERS[i], color=COLORS[i],
                       edgecolor='white', linewidth=0.6, alpha=0.85, zorder=3)
            if r["k"] >= 0:
                ax.scatter(r["rel"][r["k"], xi], r["rel"][r["k"], yi], s=130, marker=MARKERS[i], color=COLORS[i],
                           edgecolor='white', linewidth=1.5, zorder=4 + i)

        hw = m["hw"]
        ax.set_xlim(-hw, hw)
        ax.set_ylim(-hw, hw)
        ax.set_aspect('equal')
        ax.set_title(f"z = {m['z']:.0f}", size=20)
        ax.set_xlabel(rf'$\Delta {"xyz"[xi]}~[\rm kpc]$', size=18)

        spread = (rf"$\rm \sigma_{{pos}} = {m['spread']:.2g}~kpc$" if np.isfinite(m["spread"])
                  else r"$\rm \sigma_{pos}$ = N/A")
        kernel = m.get("kernel", np.nan) # Missing in caches made before it was added
        if np.isfinite(kernel):
            spread += "\n" + rf"$\rm \langle h_{{BH}} \rangle = {kernel:.2g}~kpc$"
        ax.text(0.04, 0.04, spread + f"\n{m['n_with_bh']}/{len(runs)} runs with BHs", transform=ax.transAxes,
                ha='left', va='bottom', fontsize=13, bbox=dict(facecolor='white', edgecolor='none', alpha=0.8))

    axs_map[0].set_ylabel(rf'$\Delta {"xyz"[yi]}~[\rm kpc]$', size=18) # Each map keeps its tick labels: the scales differ

    cbar = fig.colorbar(im, ax=list(axs_map), fraction=0.015, pad=0.01)
    cbar.set_label(r'$\rm \Sigma_{DM}~[M_\odot\,kpc^{-2}]$', size=16)

    key = [Line2D([], [], ls='', marker='o', ms=11, color='#444444', mec='white', label='Most massive BH'),
           Line2D([], [], ls='', marker='o', ms=5, color='#444444', mec='white', label='Other BHs'),
           Line2D([], [], ls='--', color='#555555', label=r'$\rm R_{200}$ of target halo'),
           Line2D([], [], ls='', marker='+', ms=12, mew=1.5, color='k', label='Halo centre')]
    axs_map[-1].legend(handles=key, fontsize=11, loc='upper right', framealpha=0.85)

    # ======= Offset from host centre and BH mass vs z =======

    ax_off, ax_m = axs_bot

    for i, (run, t) in enumerate(zip(runs, tracks)):
        style = dict(color=COLORS[i], marker=MARKERS[i], ms=6, lw=2, mec='white', mew=0.6)
        # A BH that is itself the group's potential minimum has offset 0, draw it at the floor
        ax_off.plot(t["z"], np.where(t["offset"] == 0, offset_floor, t["offset"]), **style)
        ax_m.plot(t["z"], t["M_BH"], **style)

    if data["softening"] is not None:
        zs = tracks[0]["z"]
        eps_c, eps_max = data["softening"]
        eps = np.minimum(eps_c / (1 + zs), eps_max) / data["h"]
        ax_off.plot(zs, eps, ls=':', lw=2, color='#777777', label='DM softening')
        ax_off.legend(fontsize=13, loc='lower left')

    for ax in axs_bot:
        for m in maps: # Tie the bottom panels to the map redshifts
            ax.axvline(m["z"], color='#bbbbbb', lw=1, zorder=0)
        ax.set_yscale('log')
        ax.grid(alpha=0.4)
        ax.set_xlabel('Redshift', size=18)

    ax_off.set_ylabel(r'$\rm r_{BH}$ from host centre [kpc]', size=18)
    ax_m.set_ylabel(r'$\rm M_{BH}~[M_\odot]$', size=18)
    ax_off.set_title('Most massive BH: offset', size=17)
    ax_m.set_title('Most massive BH: mass', size=17)

    handles = [Line2D([], [], color=COLORS[i], marker=MARKERS[i], ms=9, lw=2, mec='white', label=run["label"])
               for i, run in enumerate(runs)]
    fig.legend(handles=handles, loc='upper center', ncol=len(runs), fontsize=14, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(data["title"], size=18, y=1.045)

    fig.savefig(outname, bbox_inches='tight', dpi=200)
    plt.close(fig)

# -------------------------------------------------------
# Run
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Plot the BH positions of runs that differ only in their random seed, "
                                                 "from load_BH_position_stochasticity.py's data.")
    parser.add_argument("--families", nargs="+", required=True,
                        help="Families to plot, each the common start of its run names (the base run's name)")
    parser.add_argument("--labels", nargs="+",
                        help="Legend label of each run, overriding the saved ones (only with one family)")
    args = parser.parse_args()

    if args.labels and len(args.families) > 1:
        raise SystemExit("--labels can only be given with one family!")

    os.makedirs(plotdir, exist_ok=True)

    for family in args.families:
        cachename = cache_file(family)
        if not os.path.isfile(cachename):
            raise SystemExit(f"No {cachename}: run load_BH_position_stochasticity.py on {family} first "
                             f"(submit_load_BH_position_stochasticity.sh)!")
        with open(cachename, 'rb') as f:
            data = pickle.load(f)

        if args.labels:
            if len(args.labels) != len(data["runs"]):
                raise SystemExit(f"Got {len(args.labels)} labels for the {len(data['runs'])} runs in {cachename}!")
            for r, lab in zip(data["runs"], args.labels):
                r["label"] = lab

        outname = os.path.join(plotdir, f"{family}_BH_positions.png")
        print(f"### {family}: {[r['name'] for r in data['runs']]} → {outname}", flush = True)
        plot_figure(data, outname)
        print(f"### Saved {outname}", flush = True)
