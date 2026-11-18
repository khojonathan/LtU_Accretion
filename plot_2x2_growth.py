"""
Make the double 2x2 BH mass + bolometric luminosity figure (Full/Low Stellar x AGN/No AGN)
for the Repositioning runs, as at the bottom of Referee_comments.ipynb.

Reads the BH data straight from the simulations in each base directory, which holds the 12
runs {Bondi,FF,modFF}_{AGN,noAGN}_{stellar,lowstellar}_strict*/output/ (e.g. the _Repo_NoSF
runs in Constrained/Repositioning_NoSF). A relative base directory is taken relative to
Filepath in load_data_updated.py. The box (seed mass, labels, axis limits) comes from the
first part of the path: Constrained, Zooms, or Small_Uniform/Low_mass_seeds.

Saves Plots/Referee_plots/Repos/Double_{basedir}_4panel_BH_growth_comparison_z20_1BH.png,
with the "/" in a relative basedir replaced by "_" (e.g. Double_Constrained_Repositioning_NoSF_...)

Usage:
    python plot_2x2_growth.py Constrained/Repositioning_NoSF Zooms/Repositioning_NoSF
    python plot_2x2_growth.py /project/torrey-group/jkho/LtU_accretion/Small_Uniform/Repositioning_NoSF
"""
import argparse
import os
import numpy as np
import sys
from glob import glob
from multiprocessing import Pool

sys.path.append('/home/yja6qa/')
from torreylabtools import helpers

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from astropy import constants as cons
from astropy import units as u

from Plot_observations import plot_obs_masses
from Plot_observations_nolabel import plot_obs_masses_nolabel
from LtU_get_property import get_particle_property_LTU
from load_data_updated import Filepath, outputpath

RepoDir = os.path.dirname(os.path.abspath(__file__))

h = 0.6774
eps = 0.1 # radiative efficiency
c = cons.c.cgs.value
MsunPerGyr_to_gPerS = u.Msun.to(u.g) / u.Gyr.to(u.s)

# The plots start at z = 18
redshifts = np.arange(18, 5, -1)

# Panel of each group: rows AGN / No AGN, columns Full / Low Stellar
panels = {"AGN_S": (0, 0), "AGN_NS": (0, 1), "NAGN_S": (1, 0), "NAGN_NS": (1, 1)}

# Run name prefix of each panel: {model}_{AGN}_{stellar}_strict*
panel_runs = {"AGN_S": "AGN_stellar", "AGN_NS": "AGN_lowstellar",
              "NAGN_S": "noAGN_stellar", "NAGN_NS": "noAGN_lowstellar"}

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

def box_from_path(basedir):
    """Box of a base directory, from the first path part that names one."""
    rel = os.path.relpath(basedir, Filepath) if basedir.startswith(Filepath + os.sep) else basedir
    for part in rel.split(os.sep):
        if part in boxes:
            return part
        if part.lower() in aliases:
            return aliases[part.lower()]
    raise SystemExit(f"Can't tell the box from '{basedir}': no part of it is one of {list(boxes)} or {list(aliases)}.")

# -------------------------------------------------------
# Load masses, accretion growth and luminosities for one box
# -------------------------------------------------------

def find_run(basedir, label, model):
    """The one run directory for this panel and accretion model in basedir."""
    pattern = os.path.join(basedir, f"{model}_{panel_runs[label]}_strict*")
    matches = sorted(d for d in glob(pattern) if os.path.isdir(d))
    if len(matches) != 1:
        raise SystemExit(f"Expected one run matching {pattern}, found {len(matches)}: {matches}")
    return matches[0]

def load_run(task):
    """Most massive BH's mass, Mdot, accretion growth and Eddington rate at each redshift
    (same selection and units as process_sim in load_data_updated.py)."""

    label, model, rundir, Mseed = task
    basePath = os.path.join(rundir, outputpath) + "/"
    name = os.path.basename(rundir)
    print(f"  Loading: {rundir}", flush = True)

    out = {key: np.full(len(redshifts), np.nan) for key in ["mass", "accretion", "lum", "edd"]}

    if not os.path.isdir(basePath) or not any(n.startswith('snapdir') for n in os.listdir(basePath)):
        print(f"{name}: No snapshots in {basePath}, filling with NaNs!", flush = True)
        return label, model, out

    for i, z in enumerate(redshifts):

        BH_Mass,zout = get_particle_property_LTU(basePath,'BH_Mass',p_type=5, desired_redshift=z)

        if (BH_Mass.shape == (1,)) and (BH_Mass[0]) == 0 or (np.abs(zout - z) > 1):
            print(f"{name}: Appending NaNs at z = {z}!", flush = True)
            continue

        BH_Mdot,zout = get_particle_property_LTU(basePath,'BH_Mdot',p_type=5, desired_redshift=z)
        BH_QM,zout   = get_particle_property_LTU(basePath,'BH_CumMassGrowth_QM',p_type=5, desired_redshift=z)
        BH_RM,zout   = get_particle_property_LTU(basePath,'BH_CumMassGrowth_RM',p_type=5, desired_redshift=z)
        BH_Edd,zout  = get_particle_property_LTU(basePath,'BH_MdotEddington',p_type=5, desired_redshift=z)

        k = np.argmax(BH_Mass)
        mdot = BH_Mdot[k] * 1e10 / 0.978 * MsunPerGyr_to_gPerS # g/s
        edd  = BH_Edd[k]  * 1e10 / 0.978 * MsunPerGyr_to_gPerS

        out["mass"][i]      = BH_Mass[k] * 1e10 / h
        out["accretion"][i] = (BH_QM[k] + BH_RM[k]) * 1e10 / h + Mseed
        out["lum"][i]       = mdot * eps * c**2
        out["edd"][i]       = edd * eps * c**2

    return label, model, out

def load_box(basedir, Mseed, nproc):

    tasks = [(label, model, find_run(basedir, label, model), Mseed)
             for label in panels for model in models]

    data = {label: {} for label in panels}
    with Pool(processes=min(nproc, len(tasks))) as pool:
        for label, model, out in pool.imap_unordered(load_run, tasks):
            data[label][model] = out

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

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Make the 2x2 BH mass + luminosity plots for the runs in the given base directories.")
    parser.add_argument("basedirs", nargs="+",
                        help="Directories holding the 12 runs, absolute or relative to Filepath "
                             "(e.g. Constrained/Repositioning_NoSF)")
    parser.add_argument("--outdir", default=os.path.join(RepoDir, "Plots", "Referee_plots", "Repos"),
                        help="Directory to save the figures in (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Size the pool from the Slurm allocation, not the whole node
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", len(os.sched_getaffinity(0))))

    for arg in args.basedirs:
        basedir = os.path.normpath(os.path.join(Filepath, arg)) # Unchanged if already absolute
        if not os.path.isdir(basedir):
            raise SystemExit(f"No such directory: {basedir}")
        Box = box_from_path(basedir)
        name = os.path.relpath(basedir, Filepath) if basedir.startswith(Filepath + os.sep) else os.path.basename(basedir)
        outname = os.path.join(args.outdir, f"Double_{name.replace(os.sep, '_')}_4panel_BH_growth_comparison_z20_1BH.png")

        print(f"### {Box}: {basedir} → {outname} ({nproc} processes)", flush = True)
        data = load_box(basedir, boxes[Box]['Mseed'], nproc)
        plot_box(Box, data, outname)

    print("All plots done.", flush = True)
