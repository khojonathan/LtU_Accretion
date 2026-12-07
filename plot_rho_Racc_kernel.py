"""
Make the 2x2 figure (rows AGN / No AGN, columns Full / Low Stellar) of the mean gas density
around the most massive BH against redshift, inside two radii:
  - the ff/modff accretion radius R_acc (SinkAccretionScaleRadius / h physical kpc)
  - the BH's kernel h_BH (BH_Hsml)
for the Repositioning runs, e.g. the _Repo_NoSF runs in Constrained/Repositioning_NoSF.

Each line is the mean of log10(density) over the accretion models of that panel's runs (by
default all three, Bondi, ff and modff, with the Bondi runs measured inside the same R_acc), so
it shows 10^<log rho>. A point is left out wherever any of the averaged runs lacks that redshift
or has no gas inside the radius, so every point is an average over the same runs.

Nothing is read from the simulations here: run load_rho_Racc_kernel.py on the same base
directories first (submit_load_rho_Racc_kernel.sh), which saves
output/Temps/{basedir}_rho_Racc_kernel.hdf5 (see it for how the densities are computed).

Saves Plots/Referee_plots/Repos/{basedir}_4panel_rho_Racc_kernel.png, with the "/" in a relative
basedir replaced by "_" (e.g. Constrained_Repositioning_NoSF_4panel_rho_Racc_kernel.png), and the
averaged models added to the name when they are not all three (e.g. ..._rho_Racc_kernel_FF_modFF.png)

Usage (see submit_rho_Racc_kernel.sh):
    python plot_rho_Racc_kernel.py                                  # Constrained/Repositioning_NoSF
    python plot_rho_Racc_kernel.py Constrained/Repositioning_NoSF --models FF modFF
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
from plot_2x2_growth import RepoDir, redshifts, panels, models, boxes, box_from_path

# -------------------------------------------------------
# Settings
# -------------------------------------------------------

# The two lines of each panel: the density dataset in load_rho_Racc_kernel.py's file, and its
# radius dataset (for the log)
lines = {
    "Racc": dict(rho="rho_Racc", radius="R_acc", color='purple', ls='-',  lw=3),
    "hsml": dict(rho="rho_hsml", radius="hsml",  color='teal',   ls='--', lw=2.5),
}

def line_label(key, R_acc):
    if key == "Racc":
        return rf'Accretion radius ($R_{{\rm acc}} = {R_acc:.2f}$ kpc)'
    return r'BH kernel ($h_{\rm BH}$)'

# -------------------------------------------------------
# Data
# -------------------------------------------------------

def model_mean(data, label, use_models, key):
    """10^(mean over use_models of log10 density) of one panel, NaN wherever any model lacks data
    or has no gas inside the radius."""
    rho = np.array([data[label][model][key] for model in use_models])
    rho = np.where(rho > 0, rho, np.nan)
    mean = np.mean(np.log10(rho), axis=0)
    gaps = redshifts[np.isnan(mean)]
    if len(gaps) > 0:
        print(f"  {label}, {key}: no point at z = {list(gaps)} (a run is missing it or has no gas inside)", flush = True)
    return 10**mean

def log_radii(data, label, use_models):
    """Mean of each radius over the averaged runs and redshifts, and the mean density ratio."""
    for key, line in lines.items():
        r = np.array([data[label][model][line['radius']] for model in use_models])
        if np.isfinite(r).any():
            print(f"  {label}: {line['radius']} = {np.nanmin(r):.3f} to {np.nanmax(r):.3f} kpc "
                  f"(mean {np.nanmean(r):.3f})", flush = True)
    ratio = np.array([data[label][model]['rho_Racc'] / data[label][model]['rho_hsml'] for model in use_models])
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    if len(ratio) > 0:
        print(f"  {label}: rho_Racc / rho_hsml = {ratio.min():.3g} to {ratio.max():.3g} "
              f"(geometric mean {10**np.mean(np.log10(ratio)):.3g})", flush = True)

# -------------------------------------------------------
# Plot
# -------------------------------------------------------

def plot_box(Box, data, R_acc, use_models, outname):

    fig, axs = plt.subplots(2, 2, figsize=(7,6), sharey=True, sharex=True, gridspec_kw={'wspace':0.0, 'hspace':0.0})

    for label, (i, j) in panels.items():
        log_radii(data, label, use_models)
        for key, line in lines.items():
            # Only the Low Stellar AGN panel carries the legend
            axs[i,j].plot(redshifts, model_mean(data, label, use_models, line['rho']),
                          color=line['color'], ls=line['ls'], lw=line['lw'],
                          label=line_label(key, R_acc) if label == "AGN_NS" else None)

    # Halo and seed mass labels in the No AGN, Full Stellar panel
    axs[1,0].text(0.4,0.15,boxes[Box]['halo_label'],size=18,transform=axs[1,0].transAxes)
    axs[1,0].text(0.4,0.05,boxes[Box]['seed_label'],size=18,transform=axs[1,0].transAxes)

    axs[0,0].set_title('Full Stellar',size=20)
    axs[0,1].set_title('Low Stellar',size=20)

    axs[1,0].set_xlabel('Redshift',size=20)
    axs[1,1].set_xlabel('Redshift',size=20)

    axs[0,1].set_ylabel('AGN',rotation=270,labelpad=30,size=20)
    axs[0,1].yaxis.set_label_position("right")
    axs[1,1].set_ylabel('No AGN',rotation=270,labelpad=30,size=20)
    axs[1,1].yaxis.set_label_position("right")

    axs[0,1].legend(fontsize=11)

    fig.supylabel(r'$\langle\rho_{\rm gas}\rangle~[\rm M_\odot\,kpc^{-3}]$',x=-0.02,size=25)

    for ax in axs.flat:
        ax.set_yscale('log')
        ax.grid(alpha = 0.5)

    fig.savefig(outname,bbox_inches='tight')
    plt.close(fig)

# -------------------------------------------------------
# Command line
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Make the 2x2 plots of the mean gas density inside the ff/modff accretion "
                                                 "radius and inside the BH kernel, from load_rho_Racc_kernel.py's data.")
    parser.add_argument("basedirs", nargs="*", default=default_basedirs,
                        help="Directories holding the 12 runs, absolute or relative to Filepath (default: %(default)s)")
    parser.add_argument("--models", nargs="+", choices=list(models), default=list(models),
                        help="Accretion models to average over (default: %(default)s)")
    parser.add_argument("--outdir", default=os.path.join(RepoDir, "Plots", "Referee_plots", "Repos"),
                        help="Directory to save the figures in (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    use_models = [m for m in models if m in args.models]
    tag = "" if len(use_models) == len(models) else "_" + "_".join(use_models)

    for arg in args.basedirs:
        basedir, name = resolve(arg)
        Box = box_from_path(basedir)
        outname = os.path.join(args.outdir, f"{name.replace(os.sep, '_')}_4panel_rho_Racc_kernel{tag}.png")

        print(f"### {Box}: {basedir} → {outname}, averaging {use_models}", flush = True)
        data, R_acc = read_rho(arg, redshifts)
        plot_box(Box, data, R_acc, use_models, outname)

    print("All plots done.", flush = True)
