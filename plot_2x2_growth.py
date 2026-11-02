"""
Make the double 2x2 BH mass + bolometric luminosity figure (Full/Low Stellar x AGN/No AGN)
for the Repositioning runs, as at the bottom of Referee_comments.ipynb.

Reads output/{Box}_correctd_repo.hdf5 (written by load_data_updated.py) and saves
Plots/Referee_plots/Repos/Double_{Box}_correctd_repo_4panel_BH_growth_comparison_z20_1BH.png

Usage:
    python plot_2x2_growth.py Constrained Zooms
    python plot_2x2_growth.py small            # Low_mass_seeds
    python plot_2x2_growth.py all
"""
import argparse
import os
import numpy as np
import h5py

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from astropy import constants as cons
from astropy import units as u

from Plot_observations import plot_obs_masses
from Plot_observations_nolabel import plot_obs_masses_nolabel

RepoDir = os.path.dirname(os.path.abspath(__file__))

h = 0.6774
eps = 0.1 # radiative efficiency
c = cons.c.cgs.value
MsunPerGyr_to_gPerS = u.Msun.to(u.g) / u.Gyr.to(u.s)

# load_data_updated.py stores z = 20..6; the plots start at z = 18
redshifts = np.arange(18, 5, -1)
skip = 2

# Panel of each group: rows AGN / No AGN, columns Full / Low Stellar
panels = {"AGN_S": (0, 0), "AGN_NS": (0, 1), "NAGN_S": (1, 0), "NAGN_NS": (1, 1)}

# Drawn in this order, so the thinnest line ends up on top
models = {
    "FF":    dict(color='green',  lw=3.5, label=r'ff $\sim\rm M_{\bullet}^{0.5}$'),
    "modFF": dict(color='orange', lw=2.5, label=r'modff $\sim\rm M_{\bullet}$'),
    "Bondi": dict(color='blue',   lw=1.5, label=r'Bondi $\sim\rm M_{\bullet}^2$'),
}

boxes = {
    "Constrained":    dict(Mseed=1e-05 * 1e10 / h,
                           halo_label=r'$\bf{Large~halos}$',
                           seed_label=r'$\rm M_{seed} \approx 10^5M_\odot$'),
    "Zooms":          dict(Mseed=1.25e-06 * 1e10 / h,
                           halo_label=r'$\bf{Medium~halos}$',
                           seed_label=r'$\rm \ M_{seed} \approx 10^4M_\odot$'),
    "Low_mass_seeds": dict(Mseed=1.5625e-07 * 1e10 / h,
                           halo_label=r'$\bf{Small~halos}$',
                           seed_label=r'$\rm M_{seed} \approx 10^3M_\odot$'),
}

aliases = {
    "constrained": "Constrained", "large": "Constrained",
    "zooms": "Zooms", "zoom": "Zooms", "medium": "Zooms",
    "low_mass_seeds": "Low_mass_seeds", "small": "Low_mass_seeds", "small_uniform": "Low_mass_seeds",
}

# -------------------------------------------------------
# Load masses, accretion growth and luminosities for one box
# -------------------------------------------------------

def load_box(filename, Mseed):

    data = {label: {} for label in panels}

    with h5py.File(filename, "r") as f:
        for label in panels:
            for model in models:
                g = f[label][model]
                mdots = g['Mdots'][skip:] * MsunPerGyr_to_gPerS # g/s
                edd = g['Edd'][skip:] * MsunPerGyr_to_gPerS
                data[label][model] = {
                    "mass": g['Masses'][skip:],
                    "accretion": g['Accretion_growth'][skip:] + Mseed,
                    "lum": mdots * eps * c**2,
                    "edd": edd * eps * c**2,
                }

    return data

# -------------------------------------------------------
# Left: BH mass, right: bolometric luminosity
# -------------------------------------------------------

def plot_box(Box, data, outname):

    fig = plt.figure(figsize=(14,6))

    # Outer grid: 1 row, 2 columns
    outer = fig.add_gridspec(1, 2, wspace=0.3)

    left = outer[0].subgridspec(2, 2, wspace=0.0, hspace=0.0)
    axs_left = left.subplots(sharey=True,sharex=True)

    right = outer[1].subgridspec(2, 2, wspace=0.0, hspace=0.0)
    axs_right = right.subplots(sharey=True,sharex=True)

    # ======= Left panel =======

    for label, (i, j) in panels.items():
        for model, style in models.items():
            # Only the Low Stellar AGN panel carries the model legend
            axs_left[i,j].plot(redshifts, data[label][model]['mass'], color=style['color'], lw=style['lw'],
                               label=style['label'] if label == "AGN_NS" else None)
        for model, style in models.items():
            axs_left[i,j].plot(redshifts, data[label][model]['accretion'], color=style['color'], ls='--', lw=style['lw'])

    axs_left[1,0].plot([], [], ls='--', color='k', label='Accretion growth')
    axs_left[1,0].legend(fontsize=13,loc='upper right')

    fig.text(0.15,0.825,boxes[Box]['halo_label'],size=18)
    fig.text(0.15,0.775,boxes[Box]['seed_label'],size=18)

    axs_left[0,0].set_title('Full Stellar',size=20)
    axs_left[0,1].set_title('Low Stellar',size=20)

    axs_left[1,0].set_xlabel('Redshift',size=20)
    axs_left[1,1].set_xlabel('Redshift',size=20)

    axs_left[0,1].legend(fontsize=13)

    fig.supylabel(r'$\rm M_{BH} [M_\odot]$',x=0.05,size=25)

    if Box == "Constrained":
        for ax in axs_left.flat:
            if ax is axs_left[0,1]:
                plot_obs_masses_nolabel(ax)
            else:
                plot_obs_masses(ax)

        axs_left[1,1].legend(fontsize=10,markerfirst=False)

    for ax in axs_left.flat:
        ax.set_yscale('log')
        ax.grid(alpha = 0.5)

    # ======= Right panel =======

    for label, (i, j) in panels.items():
        # Actual luminosities
        for model, style in models.items():
            axs_right[i,j].plot(redshifts, data[label][model]['lum'], color=style['color'], lw=style['lw'])
        # Eddington luminosities
        for model, style in models.items():
            axs_right[i,j].plot(redshifts, data[label][model]['edd'], color=style['color'], ls='--', lw=4.5, alpha=0.55)

    axs_right[0,0].plot([], [], ls='--', lw=4.5, alpha=0.55, color='k', label=r'$\rm L_{Edd}$')

    for ax in axs_right.flat:
        ax.set_yscale('log')
        ax.grid(alpha = 0.5)

    if Box == "Low_mass_seeds":
        mass_ticks = [1e3,1e4]

        for ax in axs_left.flat:
            ax.set_yticks(mass_ticks)
            ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
    elif Box == "Constrained":
        for ax in axs_left.flat:
            ax.set_ylim(6e4,5e10)
        for ax in axs_right.flat:
            ax.set_ylim(2e40,1e49)

    axs_right[0,0].set_title('Full Stellar',size=20)
    axs_right[0,1].set_title('Low Stellar',size=20)
    axs_right[1,0].set_xlabel('Redshift',size=20)
    axs_right[1,1].set_xlabel('Redshift',size=20)
    axs_right[0,1].set_ylabel('AGN',rotation=270,labelpad=30,size=20)
    axs_right[0,1].yaxis.set_label_position("right")
    axs_right[1,1].set_ylabel('No AGN',rotation=270,labelpad=30,size=20)
    axs_right[1,1].yaxis.set_label_position("right")
    axs_right[0,0].set_ylabel(r'$\rm L_{bol} [erg~s^{-1}]$',y=0.0,size=25)
    axs_right[0,0].legend(fontsize=15, loc=1)

    fig.savefig(outname,bbox_inches='tight')
    plt.close(fig)

# -------------------------------------------------------
# Command line
# -------------------------------------------------------

def parse_boxes(names):
    selected = []
    for name in names:
        if name.lower() == "all":
            selected.extend(boxes)
        elif name in boxes:
            selected.append(name)
        elif name.lower() in aliases:
            selected.append(aliases[name.lower()])
        else:
            raise SystemExit(f"Unknown box '{name}'. Choose from {list(boxes)}, {list(aliases)} or 'all'.")
    return list(dict.fromkeys(selected)) # Drop repeats, keep order

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Make the 2x2 BH mass + luminosity plots for the given box(es).")
    parser.add_argument("boxes", nargs="+",
                        help="Constrained (large), Zooms (zoom/medium), Low_mass_seeds (small/small_uniform), or all")
    parser.add_argument("--input-dir", default=os.path.join(RepoDir, "output"),
                        help="Directory with {Box}_correctd_repo.hdf5 files (default: %(default)s)")
    parser.add_argument("--outdir", default=os.path.join(RepoDir, "Plots", "Referee_plots", "Repos"),
                        help="Directory to save the figures in (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    for Box in parse_boxes(args.boxes):
        file = f"{Box}_correctd_repo"
        infile = os.path.join(args.input_dir, f"{file}.hdf5")
        outname = os.path.join(args.outdir, f"Double_{file}_4panel_BH_growth_comparison_z20_1BH.png")

        print(f"### {Box}: {infile} → {outname}", flush = True)
        data = load_box(infile, boxes[Box]['Mseed'])
        plot_box(Box, data, outname)

    print("All plots done.", flush = True)
