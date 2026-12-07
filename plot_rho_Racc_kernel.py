"""
Make the two-panel figure of the mean gas density around the most massive BH against redshift
for the Repositioning runs, e.g. the _Repo_NoSF runs in Constrained/Repositioning_NoSF:
  - left:  inside the BH's kernel h_BH (BH_Hsml), in the Bondi runs
  - right: inside the ff/modff accretion radius R_acc (SinkAccretionScaleRadius / h physical kpc),
           in the ff and modff runs
The panels share their y-axis, so the two can be compared directly.

Each line is the mean of log10(density) over the panel's runs sharing one feedback setting, as
in plot_gas_T_rho.py: AGN / No AGN (red, thick: over Full and Low Stellar) and Full / Low Stellar
(blue: over AGN and No AGN). That is 2 runs per line on the left (Bondi) and 4 on the right (ff
and modff), and the line shows 10^<log rho>. A point is left out wherever any of its runs lacks
that redshift or has no gas inside the radius, so every point is an average over the same runs.

Nothing is read from the simulations here: run load_rho_Racc_kernel.py on the same base
directories first (submit_load_rho_Racc_kernel.sh), which saves
output/Temps/{basedir}_rho_Racc_kernel.hdf5 (see it for how the densities are computed).

Saves Plots/Referee_plots/Repos/{basedir}_rho_Racc_kernel.png, with the "/" in a relative basedir
replaced by "_" (e.g. Constrained_Repositioning_NoSF_rho_Racc_kernel.png)

Usage (see submit_rho_Racc_kernel.sh):
    python plot_rho_Racc_kernel.py                                  # Constrained/Repositioning_NoSF
    python plot_rho_Racc_kernel.py Constrained/Repositioning_NoSF Zooms/Repositioning_NoSF
"""
import argparse
import os
import sys

sys.path.append('/home/yja6qa/torreylabtools/')
import helpers

import numpy as np

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt

from load_data_updated import resolve
from load_rho_Racc_kernel import read_rho, default_basedirs
from plot_2x2_growth import RepoDir, redshifts, boxes, box_from_path

# -------------------------------------------------------
# Settings
# -------------------------------------------------------

# The two panels: the density and radius datasets in load_rho_Racc_kernel.py's file, and the
# accretion models averaged over
columns = [
    dict(rho="rho_hsml", radius="hsml",  models=["Bondi"]),
    dict(rho="rho_Racc", radius="R_acc", models=["FF", "modFF"]),
]

def column_title(c, R_acc):
    if c == 0:
        return r'Bondi: $r < h_{\rm BH}$'
    return rf'ff/modff: $r < R_{{\rm acc}} = {R_acc:.2f}$ kpc'

# Lines: mean over the runs of these feedback groups (load_data_updated.py's labels), with the
# styles of plot_gas_T_rho.py
groups = {
    'AGN':          dict(labels=['AGN_S', 'AGN_NS'],   color='red',  ls='-',  lw=3),
    'No AGN':       dict(labels=['NAGN_S', 'NAGN_NS'], color='red',  ls='--', lw=3),
    'Full Stellar': dict(labels=['AGN_S', 'NAGN_S'],   color='blue', ls='-',  lw=1.5),
    'Low Stellar':  dict(labels=['AGN_NS', 'NAGN_NS'], color='blue', ls='--', lw=1.5),
}

all_labels = ['AGN_S', 'AGN_NS', 'NAGN_S', 'NAGN_NS']

# -------------------------------------------------------
# Data
# -------------------------------------------------------

def group_mean(data, col, gname):
    """10^(mean of log10 density) over the runs of one group in one panel, NaN wherever any of
    them lacks data or has no gas inside the radius."""
    rho = np.array([data[label][model][col['rho']] for label in groups[gname]['labels'] for model in col['models']])
    rho = np.where(rho > 0, rho, np.nan)
    mean = np.mean(np.log10(rho), axis=0)
    gaps = redshifts[np.isnan(mean)]
    if len(gaps) > 0:
        print(f"  {'/'.join(col['models'])} {col['rho']}, {gname}: no point at z = {list(gaps)} "
              f"(a run is missing it or has no gas inside)", flush = True)
    return 10**mean

def log_radius(data, col):
    """Range of the panel's radius over its runs and redshifts."""
    r = np.array([data[label][model][col['radius']] for label in all_labels for model in col['models']])
    if np.isfinite(r).any():
        print(f"  {'/'.join(col['models'])}: {col['radius']} = {np.nanmin(r):.3f} to {np.nanmax(r):.3f} kpc "
              f"(mean {np.nanmean(r):.3f})", flush = True)

# -------------------------------------------------------
# Plot
# -------------------------------------------------------

def plot_box(Box, data, R_acc, outname):

    fig, axs = plt.subplots(1, 2, figsize=(12,5.5), sharey=True, sharex=True, gridspec_kw={'wspace':0.0})

    for c, col in enumerate(columns):
        log_radius(data, col)
        for gname, g in groups.items():
            axs[c].plot(redshifts, group_mean(data, col, gname), color=g['color'], ls=g['ls'], lw=g['lw'],
                        label=gname)
        axs[c].set_title(column_title(c, R_acc), size=20)
        axs[c].set_xlabel('Redshift', size=20)

    # Halo and seed mass labels in the left panel, the feedback legend in the right one
    axs[0].text(0.05,0.12,boxes[Box]['halo_label'],size=18,transform=axs[0].transAxes)
    axs[0].text(0.05,0.04,boxes[Box]['seed_label'],size=18,transform=axs[0].transAxes)
    axs[1].legend(fontsize=13)

    axs[0].set_ylabel(r'$\langle\rho_{\rm gas}\rangle~[\rm M_\odot\,kpc^{-3}]$', size=25)

    for ax in axs:
        ax.set_yscale('log')
        ax.grid(alpha = 0.5)

    fig.savefig(outname,bbox_inches='tight')
    plt.close(fig)

# -------------------------------------------------------
# Command line
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Plot the mean gas density inside the BH kernel (Bondi runs) next to that "
                                                 "inside the ff/modff accretion radius (ff and modff runs), from "
                                                 "load_rho_Racc_kernel.py's data.")
    parser.add_argument("basedirs", nargs="*", default=default_basedirs,
                        help="Directories holding the 12 runs, absolute or relative to Filepath (default: %(default)s)")
    parser.add_argument("--outdir", default=os.path.join(RepoDir, "Plots", "Referee_plots", "Repos"),
                        help="Directory to save the figures in (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    for arg in args.basedirs:
        basedir, name = resolve(arg)
        Box = box_from_path(basedir)
        outname = os.path.join(args.outdir, f"{name.replace(os.sep, '_')}_rho_Racc_kernel.png")

        print(f"### {Box}: {basedir} → {outname}", flush = True)
        data, R_acc = read_rho(arg, redshifts)
        plot_box(Box, data, R_acc, outname)

    print("All plots done.", flush = True)
