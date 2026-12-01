"""
Make the 2x3 figure of the gas density and temperature around the most massive BH against
redshift for the three ICs (columns: Large / Medium / Small halos), as in cells 15-18 of
LtU_Accretion_Paper_Figs.ipynb (Plots/Big_T_rho_rotated_samey.png), for the runs
{Bondi,FF,modFF}_{AGN,noAGN}_{stellar,lowstellar}_* in one base directory per IC, e.g. the
_Repo_NoSF runs in {Constrained,Zooms,Small_Uniform}/Repositioning_NoSF.

Top row:    log BH_Density, the gas density the most massive BH sees [Msun / physical kpc^3].
Bottom row: log of the mean temperature of the gas cells inside that BH's kernel (BH_Hsml) [K].
Each line is the mean (of the logs) over the six runs sharing one setting: AGN / No AGN (red,
thick: 3 accretion models x 2 stellar settings) and Stellar / Low Stellar (blue: 3 accretion
models x 2 AGN settings). A point is left out wherever any of its six runs lacks that redshift,
so every point is an average over the same runs.

Nothing is read from the snapshots here: run load_gas_T_rho.py on the same base directories
first (submit_load_gas_T_rho.sh), which saves output/Temps/{basedir}_gas_BH_properties.hdf5
(see it for how the quantities are computed).

Usage (see submit_gas_T_rho.sh):
    python plot_gas_T_rho.py                      # Repositioning_NoSF runs of the three ICs
    python plot_gas_T_rho.py --large Constrained/Repositioning --medium Zooms/Repositioning \
        --small Small_Uniform/Repositioning
"""
import argparse
import os

import h5py
import numpy as np

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from load_data_updated import resolve
from load_gas_T_rho import redshifts, ics, data_file

# -------------------------------------------------------
# Settings
# -------------------------------------------------------

# Lines: runs whose name has `value` as its `part`-th "_"-separated piece
# ({model}_{AGN|noAGN}_{stellar|lowstellar}_...)
groups = {
    'AGN':         dict(part=1, value='AGN',        color='red',  ls='-',  lw=3),
    'No AGN':      dict(part=1, value='noAGN',      color='red',  ls='--', lw=3),
    'Stellar':     dict(part=2, value='stellar',    color='blue', ls='-',  lw=1.5),
    'Low Stellar': dict(part=2, value='lowstellar', color='blue', ls='--', lw=1.5),
}

# y-axis limits of the paper figure; None to fit the data
rho_lim = (6.7, 12.5)
T_lim = (4.2, 6.1)

RepoDir = os.path.dirname(os.path.abspath(__file__))

# -------------------------------------------------------
# The figure
# -------------------------------------------------------

def read_box(h5name):
    """Run names, and log BH_Density and log mean kernel gas temperature as [run, redshift]
    arrays (NaN where there's no data)."""
    with h5py.File(h5name, 'r') as f:
        names = list(f.keys())
        rho = np.full((len(names), len(redshifts)), np.nan)
        T = np.full((len(names), len(redshifts)), np.nan)
        for i, name in enumerate(names):
            for j, z in enumerate(redshifts):
                key = f'z_{z}'
                if key not in f[name] or f[name][key].attrs.get('empty', False):
                    continue
                zgrp = f[name][key]
                rho[i, j] = np.log10(zgrp.attrs['bh_rho'])
                temps = zgrp['gas_temps'][...]
                if len(temps) > 0:
                    T[i, j] = np.log10(np.mean(temps))
    return names, rho, T

def group_means(names, values, label):
    """Mean over the runs of each group, NaN wherever any of its runs is missing."""
    means = {}
    for gname, g in groups.items():
        members = [i for i, n in enumerate(names) if n.split("_")[g['part']] == g['value']]
        if not members:
            continue
        means[gname] = np.mean(values[members], axis=0)
        gaps = redshifts[np.isnan(means[gname])]
        if len(gaps) > 0:
            print(f"  {label}, {gname}: no point at z = {list(gaps)} (a run is missing it)", flush = True)
    return means

def plot_figure(data, outname):

    fig, axs = plt.subplots(2, 3, sharex=True, figsize=(14, 7))

    for c, col in enumerate(ics):
        if data.get(col) is None or not np.isfinite(data[col][1]).any():
            for ax in axs[:, c]:
                ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, ha='center', va='center', fontsize=20, color='gray')
            continue

        names, rho, T = data[col]
        for r, (values, label) in enumerate([(rho, 'rho'), (T, 'T')]):
            for gname, mean in group_means(names, values, f"{ics[col]['title']} {label}").items():
                g = groups[gname]
                axs[r, c].plot(redshifts, mean, color=g['color'], ls=g['ls'], lw=g['lw'])

            finite = values[np.isfinite(values)]
            if len(finite) > 0:
                print(f"  {ics[col]['title']} log {label}: runs span {finite.min():.2f} to {finite.max():.2f}", flush = True)

    for c, col in enumerate(ics):
        axs[0, c].set_title(ics[col]['title'], fontsize=30)

    axs[0, 0].set_ylabel(r'$\log \rho\,[\rm M_\odot\,kpc^{-3}]$', fontsize=25)
    axs[1, 0].set_ylabel(r'$\log T\,[\rm K]$', fontsize=25)

    for r, lim in enumerate([rho_lim, T_lim]):
        for ax in axs[r]:
            if lim is not None:
                ax.set_ylim(*lim)
            ax.grid(alpha=0.5)
            if ax is not axs[r][0]:
                ax.tick_params(labelleft=False)
            if r == 1:
                ax.set_xlabel('Redshift', fontsize=25)
        if lim is None: # Share the fitted limits across the row
            lo = min(ax.get_ylim()[0] for ax in axs[r])
            hi = max(ax.get_ylim()[1] for ax in axs[r])
            for ax in axs[r]:
                ax.set_ylim(lo, hi)

    # Legend from proxies, so it's there even if the Small column has no data
    handles = [Line2D([], [], color=g['color'], ls=g['ls'], lw=g['lw'], label=gname) for gname, g in groups.items()]
    axs[0, 2].legend(handles=handles, fontsize=18)

    fig.tight_layout()
    fig.subplots_adjust(hspace=0, wspace=0)
    fig.savefig(outname)
    plt.close(fig)

# -------------------------------------------------------
# Command line
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Make the 2x3 gas density + temperature vs redshift figure for the three ICs "
                                                 "from load_gas_T_rho.py's data.")
    for col, ic in ics.items():
        parser.add_argument(f"--{col}", default=ic['default'],
                            help=f"Base directory of the {ic['title']} runs, absolute or relative to Filepath (default: %(default)s)")
    parser.add_argument("--outdir", default=os.path.join(RepoDir, "Plots", "Referee_plots", "Repos"),
                        help="Directory to save the figure in (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    data = {}
    for col in ics:
        h5name = data_file(getattr(args, col))
        if os.path.isfile(h5name):
            print(f"### {ics[col]['title']}: {h5name}", flush = True)
            data[col] = read_box(h5name)
        else:
            print(f"Warning: no {h5name} (run load_gas_T_rho.py first), the {ics[col]['title']} column will be empty", flush = True)

    tag = os.path.basename(resolve(args.large)[0]) # e.g. Repositioning_NoSF
    outname = os.path.join(args.outdir, f"Big_T_rho_{tag}.png")
    plot_figure(data, outname)
    print(f"Saved {outname}", flush = True)
