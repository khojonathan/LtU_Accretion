"""
Make the 2x2 figure of the gas and stars inside the ff/modff accretion radius R_acc around the
most massive BH against redshift, for the Repositioning runs, e.g. the _Repo_NoSF runs in
Constrained/Repositioning_NoSF:
  top left:     gas mass inside R_acc [Msun]
  top right:    stellar mass inside R_acc [Msun] (without wind particles)
  bottom left:  SFR of the gas inside R_acc [Msun/yr]
  bottom right: net gas inflow rate through the sphere of radius R_acc [Msun/yr] (> 0 for inflow)
R_acc = SinkAccretionScaleRadius / h physical kpc (0.85 kpc for the Repositioning_NoSF runs) is
the sphere whose gas mass sets the ff and modff accretion rates.

Each panel has one line per feedback setting (AGN / No AGN x Full / Low Stellar), the mean over
that setting's ff and modff runs. The means are arithmetic, since an SFR can be 0 and a net flux
negative. A point is left out wherever either run lacks that redshift.

Nothing is read from the simulations here: run load_rho_Racc_kernel.py on the same base
directories first (submit_load_rho_Racc_kernel.sh), which saves
output/Temps/{basedir}_rho_Racc_kernel.hdf5 (see it for how the quantities are computed, e.g.
the shell and velocity frame of the net flux).

Saves Plots/Referee_plots/Repos/{basedir}_Racc_gas_budget.png, with the "/" in a relative basedir
replaced by "_" (e.g. Constrained_Repositioning_NoSF_Racc_gas_budget.png)

Usage (see submit_Racc_gas_budget.sh):
    python plot_Racc_gas_budget.py                                  # Constrained/Repositioning_NoSF
    python plot_Racc_gas_budget.py Constrained/Repositioning_NoSF Zooms/Repositioning_NoSF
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

# Accretion models averaged over in each line
models = ["FF", "modFF"]

# Panels: dataset in load_rho_Racc_kernel.py's file, its place, y-axis label and scale
quantities = {
    "M_in_Racc":      dict(pos=(0,0), ylabel=r'$M_{\rm gas}\,[\rm M_\odot]$',                  scale='log'),
    "M_star_in_Racc": dict(pos=(0,1), ylabel=r'$M_*\,[\rm M_\odot]$',                         scale='log'),
    "SFR_in_Racc":    dict(pos=(1,0), ylabel=r'${\rm SFR}\,[\rm M_\odot\,yr^{-1}]$',           scale='log'),
    "Mdot_net_Racc":  dict(pos=(1,1), ylabel=r'Net inflow $[\rm M_\odot\,yr^{-1}]$',           scale='symlog'),
}

# Linear range of the symlog net inflow axis [Msun/yr]
flux_linthresh = 0.1

# Lines: load_data_updated.py's feedback labels; colour by AGN, line style by stellar feedback
lines = {
    'AGN_S':   dict(label='AGN, Full Stellar',    color='red',  ls='-',  lw=3),
    'AGN_NS':  dict(label='AGN, Low Stellar',     color='red',  ls='--', lw=3),
    'NAGN_S':  dict(label='No AGN, Full Stellar', color='blue', ls='-',  lw=2),
    'NAGN_NS': dict(label='No AGN, Low Stellar',  color='blue', ls='--', lw=2),
}

# -------------------------------------------------------
# Data
# -------------------------------------------------------

def model_mean(data, label, key):
    """Mean over the ff and modff runs of one feedback setting, NaN wherever either lacks data."""
    mean = np.mean([data[label][model][key] for model in models], axis=0)
    gaps = redshifts[np.isnan(mean)]
    if len(gaps) > 0:
        print(f"  {key}, {lines[label]['label']}: no point at z = {list(gaps)} (a run is missing it)", flush = True)
    return mean

# -------------------------------------------------------
# Plot
# -------------------------------------------------------

def plot_box(Box, data, R_acc, outname):

    fig, axs = plt.subplots(2, 2, figsize=(13,9), sharex=True, gridspec_kw={'hspace':0.0, 'wspace':0.3})

    for key, q in quantities.items():
        ax = axs[q['pos']]
        for label, line in lines.items():
            mean = model_mean(data, label, key)
            ax.plot(redshifts, mean, color=line['color'], ls=line['ls'], lw=line['lw'], label=line['label'])
            print(f"  {key}, {line['label']}: {mean[-1]:.3g} at z = {redshifts[-1]}", flush = True)

        ax.set_ylabel(q['ylabel'], size=22)
        if q['scale'] == 'symlog':
            ax.set_yscale('symlog', linthresh=flux_linthresh)
            ax.axhline(0, color='k', lw=1)
        else:
            ax.set_yscale('log')
        ax.grid(alpha = 0.5)

    for ax in axs[1]:
        ax.set_xlabel('Redshift', size=20)

    axs[0,0].legend(fontsize=13)

    fig.suptitle(rf"{boxes[Box]['halo_label']}, {boxes[Box]['seed_label']}: inside $R_{{\rm acc}} = {R_acc:.2f}$ kpc, "
                 rf"mean of the ff and modff runs", size=20)

    fig.savefig(outname,bbox_inches='tight')
    plt.close(fig)

# -------------------------------------------------------
# Command line
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Plot the gas mass, stellar mass, SFR and net gas inflow rate inside the "
                                                 "ff/modff accretion radius, from load_rho_Racc_kernel.py's data.")
    parser.add_argument("basedirs", nargs="*", default=default_basedirs,
                        help="Directories holding the 12 runs, absolute or relative to Filepath (default: %(default)s)")
    parser.add_argument("--outdir", default=os.path.join(RepoDir, "Plots", "Referee_plots", "Repos"),
                        help="Directory to save the figures in (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    for arg in args.basedirs:
        basedir, name = resolve(arg)
        Box = box_from_path(basedir)
        outname = os.path.join(args.outdir, f"{name.replace(os.sep, '_')}_Racc_gas_budget.png")

        print(f"### {Box}: {basedir} → {outname}", flush = True)
        data, R_acc = read_rho(arg, redshifts)
        missing = [key for key in quantities if any(key not in data[label][model] for label in lines for model in models)]
        if missing:
            raise SystemExit(f"No {missing} saved for {arg}: rerun load_rho_Racc_kernel.py {arg} (submit_load_rho_Racc_kernel.sh)!")
        plot_box(Box, data, R_acc, outname)

    print("All plots done.", flush = True)
