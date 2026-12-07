"""
Make the 2x2 M_BH / M_* vs redshift figure (Full/Low Stellar x AGN/No AGN) for the
Repositioning runs, as in the "BH mass to stellar mass ratio" cell of Referee_comments.ipynb,
with the lenient seeding runs of the same box added as dashed lines in the AGN, Full Stellar panel.

M_BH is the mass of the most massive BH, and M_* the stellar mass of the FoF group (--mstar fof,
the default) or the SUBFIND subhalo (--mstar subfind) that holds that BH. Nothing is read from the
simulations here:
  - the 12 strict runs of each base directory come from load_data_updated.py's file for it
    (output/{basedir}.hdf5), so run load_data_updated.py on the same base directories first
  - the lenient runs come from extract_lenient_data.py's file, which sets which runs they are
    (the _correctd ff and modff runs where they exist)
Both are run by submit_load_data.sh.

Saves Plots/Referee_plots/Mbh_Mstar/{basedir}_4panel_Mbh_Mstar_{FoF|Subfind}_comparison.png, with
the "/" in a relative basedir replaced by "_" (e.g.
Constrained_Repositioning_NoSF_4panel_Mbh_Mstar_FoF_comparison.png)

Usage:
    python plot_Mbh_Mstar.py Constrained/Repositioning_NoSF Zooms/Repositioning_NoSF
    python plot_Mbh_Mstar.py Small_Uniform/Repositioning_NoSF --mstar subfind --no-lenient
"""
import argparse
import os
import numpy as np

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt

from Plot_observations_ratio import plot_obs_mass_ratios
from load_data_updated import read_box, resolve
from extract_lenient_data import read_lenient
from plot_2x2_growth import RepoDir, redshifts, panels, models, boxes, box_from_path

# Panel the lenient runs go in
lenient_panel = "AGN_S"

# M_* (--mstar): stellar mass of the FoF group or of the SUBFIND subhalo holding the BH. key and
# lenient_key are its datasets in load_data_updated.py's and extract_lenient_data.py's files, and
# tag goes in the figure's file name
mstar_options = {
    "fof":     dict(key="HostGroupStellarMasses", lenient_key="HostGroupStellarMass", tag="FoF"),
    "subfind": dict(key="HostHaloStellarMasses",  lenient_key="HostStellarMass",      tag="Subfind"),
}

# -------------------------------------------------------
# Data
# -------------------------------------------------------

def load_box(Box, arg, lenient, mstar):
    """{group label or "lenient": {model: {"mass", "mstar"}}} at the plotted redshifts, with the
    stellar masses of mstar_options[mstar]."""

    key, lenient_key = mstar_options[mstar]["key"], mstar_options[mstar]["lenient_key"]

    saved = read_box(arg, redshifts)
    if any(key not in saved[label][model] for label in panels for model in models):
        raise SystemExit(f"No {key} saved for {arg}, rerun load_data_updated.py {arg} (submit_load_data.sh)!")
    data = {label: {model: {"mass":  saved[label][model]["Masses"],
                            "mstar": saved[label][model][key]}
                    for model in models}
            for label in panels}

    data["lenient"] = {}
    if lenient:
        runs, zs = read_lenient(Box)
        if any(lenient_key not in runs[model] for model in models):
            raise SystemExit(f"No {lenient_key} saved for the lenient runs, rerun extract_lenient_data.py (submit_load_data.sh)!")
        idx = [np.flatnonzero(np.isclose(zs, z)) for z in redshifts]
        for model in models:
            get = lambda d: np.array([runs[model][d][i[0]] if len(i) else np.nan for i in idx])
            data["lenient"][model] = {"mass": get("Mass"), "mstar": get(lenient_key)}

    return data

# -------------------------------------------------------
# Plot
# -------------------------------------------------------

def mass_ratio(mbh, mstar):
    # Snapshots with no host stellar mass (stored as 0 or nan) are left as gaps
    mstar = np.where(mstar > 0, mstar, np.nan)
    return mbh / mstar

def plot_box(Box, data, outname):

    fig, axs = plt.subplots(2, 2, figsize=(7,6), sharey=True, sharex=True, gridspec_kw={'wspace':0.0, 'hspace':0.0})

    for label, (i, j) in panels.items():
        for model, style in models.items():
            # Only the Low Stellar AGN panel carries the model legend
            axs[i,j].plot(redshifts, mass_ratio(data[label][model]['mass'], data[label][model]['mstar']),
                          color=style['color'], lw=style['lw'],
                          label=style['label'] if label == "AGN_NS" else None)

    # Lenient seeding
    if data["lenient"]:
        i, j = panels[lenient_panel]
        for model, style in models.items():
            axs[i,j].plot(redshifts, mass_ratio(data["lenient"][model]['mass'], data["lenient"][model]['mstar']),
                          color=style['color'], ls='--', lw=style['lw'])
        axs[i,j].plot([], [], ls='--', color='k', label='Lenient seeding')
        axs[i,j].legend(fontsize=13, loc='lower right')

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

    axs[0,1].legend(fontsize=13)

    # Observed AGN M_BH/M_*, shown for the Constrained box as in the BH mass plots
    if Box == "Constrained":
        for ax in axs.flat:
            plot_obs_mass_ratios(ax, labels = ax is not axs[0,1])

        axs[1,1].legend(fontsize=10,markerfirst=False)

    fig.supylabel(r'$\rm M_{BH}/M_*$',x=-0.02,size=25)

    for ax in axs.flat:
        ax.set_yscale('log')
        ax.grid(alpha = 0.5)

    fig.savefig(outname,bbox_inches='tight')
    plt.close(fig)

# -------------------------------------------------------
# Command line
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Make the 2x2 M_BH/M_* vs redshift plots for the runs in the given base directories.")
    parser.add_argument("basedirs", nargs="+",
                        help="Directories holding the 12 runs, absolute or relative to Filepath "
                             "(e.g. Constrained/Repositioning_NoSF)")
    parser.add_argument("--no-lenient", dest="lenient", action="store_false",
                        help="Leave out the lenient seeding runs")
    parser.add_argument("--mstar", choices=list(mstar_options), default="fof",
                        help="M_*: stellar mass of the BH's FoF group or SUBFIND subhalo (default: %(default)s)")
    parser.add_argument("--outdir", default=os.path.join(RepoDir, "Plots", "Referee_plots", "Mbh_Mstar"),
                        help="Directory to save the figures in (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    for arg in args.basedirs:
        basedir, name = resolve(arg)
        Box = box_from_path(basedir)
        tag = mstar_options[args.mstar]["tag"]
        outname = os.path.join(args.outdir, f"{name.replace(os.sep, '_')}_4panel_Mbh_Mstar_{tag}_comparison.png")

        print(f"### {Box}: {basedir} → {outname}", flush = True)
        data = load_box(Box, arg, args.lenient, args.mstar)
        plot_box(Box, data, outname)

    print("All plots done.", flush = True)
