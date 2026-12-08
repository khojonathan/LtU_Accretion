"""
Make the three-panel figure of the gas around the most massive BH against redshift for the
Repositioning runs, e.g. the _Repo_NoSF runs in Constrained/Repositioning_NoSF:
  - left:   mean gas density inside the BH's kernel h_BH (BH_Hsml), in the Bondi runs
  - middle: mean temperature of the gas cells inside h_BH, in the Bondi runs
  - right:  mean gas density inside the ff/modff accretion radius R_acc
            (SinkAccretionScaleRadius / h physical kpc), in the ff and modff runs
The two density panels have the same y-limits (the right one has its axis on the right), so they
can be compared directly.

Two versions of the figure are made, differing in their lines. Each line is the mean of
log10(value) over its runs in the panel and shows 10^<log value>:
  - {basedir}_rho_Racc_kernel.png: one line per feedback setting, as in plot_gas_T_rho.py:
    AGN / No AGN (red, thick: over Full and Low Stellar) and Full / Low Stellar (blue: over AGN
    and No AGN). That is 2 runs per line in the Bondi panels and 4 in the ff/modff one.
  - {basedir}_rho_Racc_kernel_per_variation.png: one line per feedback variation (AGN or not
    × Full or Low Stellar; red = AGN, blue = No AGN, solid = Full, dashed = Low Stellar), as in
    plot_Racc_gas_budget.py. That is the single Bondi run in the Bondi panels, and the mean of
    the ff and modff runs in the right one.
A point is left out wherever any of its runs lacks that redshift or has no gas inside the
radius, so every point is an average over the same runs.

Nothing is read from the simulations here: run load_rho_Racc_kernel.py on the same base
directories first (submit_load_rho_Racc_kernel.sh), which saves
output/Temps/{basedir}_rho_Racc_kernel.hdf5 (see it for how the densities and temperatures are
computed).

Saves both in Plots/Referee_plots/Repos/, with the "/" in a relative basedir replaced by "_"
(e.g. Constrained_Repositioning_NoSF_rho_Racc_kernel.png)

Usage (see submit_rho_Racc_kernel.sh):
    python plot_rho_Racc_kernel.py                                  # Constrained/Repositioning_NoSF
    python plot_rho_Racc_kernel.py Constrained/Repositioning_NoSF Zooms/Repositioning_NoSF
"""
import argparse
import os
import sys

sys.path.append('/home/yja6qa/torreylabtools/')
import helpers

import h5py
import numpy as np

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt

from load_data_updated import resolve
from load_rho_Racc_kernel import read_rho, default_basedirs, data_file
from plot_2x2_growth import RepoDir, redshifts, boxes, box_from_path

# -------------------------------------------------------
# Settings
# -------------------------------------------------------

rho_label = r'$\langle\rho_{\rm gas}\rangle~[\rm M_\odot\,kpc^{-3}]$'
T_label = r'$\langle T_{\rm gas}\rangle~[\rm K]$'

# The panels, left to right: the dataset in load_rho_Racc_kernel.py's file, the radius it's
# measured inside, and the accretion models averaged over
panels = [
    dict(field="rho_hsml", radius="hsml",  models=["Bondi"],        ylabel=rho_label),
    dict(field="T_hsml",   radius="hsml",  models=["Bondi"],        ylabel=T_label),
    dict(field="rho_Racc", radius="R_acc", models=["FF", "modFF"], ylabel=rho_label),
]
rho_panels = [0, 2] # Given the same y-limits

def panel_title(col, d):
    """d: SinkAccretionScaleRadius [physical kpc/h], as set in the param files."""
    if col['radius'] == 'hsml':
        return r'Bondi: $r < h_{\rm BH}$'
    return rf'ff/modff: $r < d = {d:g}\,h^{{-1}}$ kpc'

def scale_radius(arg):
    """SinkAccretionScaleRadius [physical kpc/h] saved with load_rho_Racc_kernel.py's data."""
    with h5py.File(data_file(arg), 'r') as f:
        return float(f.attrs['SinkAccretionScaleRadius'])

# Lines of each version of the figure: mean over the runs of these feedback labels
# (load_data_updated.py's). By feedback setting, with the styles of plot_gas_T_rho.py
groups = {
    'AGN':          dict(labels=['AGN_S', 'AGN_NS'],   color='red',  ls='-',  lw=3),
    'No AGN':       dict(labels=['NAGN_S', 'NAGN_NS'], color='red',  ls='--', lw=3),
    'Full Stellar': dict(labels=['AGN_S', 'NAGN_S'],   color='blue', ls='-',  lw=1.5),
    'Low Stellar':  dict(labels=['AGN_NS', 'NAGN_NS'], color='blue', ls='--', lw=1.5),
}

# By feedback variation, with the styles of plot_Racc_gas_budget.py
variations = {
    'AGN, Full Stellar':    dict(labels=['AGN_S'],   color='red',  ls='-',  lw=3),
    'AGN, Low Stellar':     dict(labels=['AGN_NS'],  color='red',  ls='--', lw=3),
    'No AGN, Full Stellar': dict(labels=['NAGN_S'],  color='blue', ls='-',  lw=2),
    'No AGN, Low Stellar':  dict(labels=['NAGN_NS'], color='blue', ls='--', lw=2),
}

# File name suffix of each version
versions = {'': groups, '_per_variation': variations}

all_labels = ['AGN_S', 'AGN_NS', 'NAGN_S', 'NAGN_NS']

# -------------------------------------------------------
# Data
# -------------------------------------------------------

def group_mean(data, col, lines, gname):
    """10^(mean of log10 value) over the runs of one line in one panel, NaN wherever any of
    them lacks data or has no gas inside the radius."""
    vals = np.array([data[label][model][col['field']] for label in lines[gname]['labels'] for model in col['models']])
    vals = np.where(vals > 0, vals, np.nan)
    mean = np.mean(np.log10(vals), axis=0)
    gaps = redshifts[np.isnan(mean)]
    if len(gaps) > 0:
        print(f"  {'/'.join(col['models'])} {col['field']}, {gname}: no point at z = {list(gaps)} "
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

def plot_box(Box, data, d, lines, outname):

    fig, axs = plt.subplots(1, 3, figsize=(18,5.5), sharex=True, gridspec_kw={'wspace':0.3})

    for c, col in enumerate(panels):
        for gname, g in lines.items():
            axs[c].plot(redshifts, group_mean(data, col, lines, gname), color=g['color'], ls=g['ls'], lw=g['lw'],
                        label=gname)
        axs[c].set_title(panel_title(col, d), size=20)
        axs[c].set_xlabel('Redshift', size=20)
        axs[c].set_ylabel(col['ylabel'], size=25)
        axs[c].set_yscale('log')
        axs[c].grid(alpha = 0.5)

    # Same y-limits in the density panels, with the right one's axis on the right
    lo = min(axs[c].get_ylim()[0] for c in rho_panels)
    hi = max(axs[c].get_ylim()[1] for c in rho_panels)
    for c in rho_panels:
        axs[c].set_ylim(lo, hi)
    axs[2].yaxis.tick_right()
    axs[2].yaxis.set_label_position('right')

    # Halo and seed mass labels in the left panel, the feedback legend in the right one
    axs[0].text(0.05,0.12,boxes[Box]['halo_label'],size=18,transform=axs[0].transAxes)
    axs[0].text(0.05,0.04,boxes[Box]['seed_label'],size=18,transform=axs[0].transAxes)
    axs[2].legend(fontsize=13)

    fig.savefig(outname,bbox_inches='tight')
    plt.close(fig)

# -------------------------------------------------------
# Command line
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Plot the mean gas density and temperature inside the BH kernel (Bondi "
                                                 "runs) next to the mean gas density inside the ff/modff accretion radius "
                                                 "(ff and modff runs), from load_rho_Racc_kernel.py's data.")
    parser.add_argument("basedirs", nargs="*", default=default_basedirs,
                        help="Directories holding the 12 runs, absolute or relative to Filepath (default: %(default)s)")
    parser.add_argument("--outdir", default=os.path.join(RepoDir, "Plots", "Referee_plots", "Repos"),
                        help="Directory to save the figures in (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    for arg in args.basedirs:
        basedir, name = resolve(arg)
        Box = box_from_path(basedir)

        print(f"### {Box}: {basedir}", flush = True)
        data, _ = read_rho(arg, redshifts)
        d = scale_radius(arg)
        missing = sorted({col['field'] for col in panels for label in all_labels for model in col['models']
                          if col['field'] not in data[label][model]})
        if missing:
            raise SystemExit(f"No {missing} saved for {arg}: rerun load_rho_Racc_kernel.py {arg} (submit_load_rho_Racc_kernel.sh)!")

        for col in {(col['radius'], tuple(col['models'])): col for col in panels}.values():
            log_radius(data, col)

        for suffix, lines in versions.items():
            outname = os.path.join(args.outdir, f"{name.replace(os.sep, '_')}_rho_Racc_kernel{suffix}.png")
            print(f"### → {outname}", flush = True)
            plot_box(Box, data, d, lines, outname)

    print("All plots done.", flush = True)
