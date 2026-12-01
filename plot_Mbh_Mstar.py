"""
Make the 2x2 M_BH / M_* vs redshift figure (Full/Low Stellar x AGN/No AGN) for the
Repositioning runs, as in the "BH mass to stellar mass ratio" cell of Referee_comments.ipynb,
with the lenient seeding runs of the same box added as dashed lines in the AGN, Full Stellar panel.

M_BH is the mass of the most massive BH, and M_* the stellar mass of the subhalo that holds that
BH, both read straight from the simulations. The strict runs are the 12 runs
{Bondi,FF,modFF}_{AGN,noAGN}_{stellar,lowstellar}_strict*/output/ in each base directory (found as
in plot_2x2_growth.py), and the lenient runs are set per box in lenient_runs below, with the
_correctd ff and modff runs used where they exist.

The host subhalo is found from the BH's place in the snapshot, which is stored in group and then
subhalo order, so in the lenient runs with many BHs it is the host of the most massive BH. In the
strict runs with one BH, it is the same subhalo as in load_data_updated.py.

Saves Plots/Referee_plots/Mbh_Mstar/{basedir}_4panel_Mbh_Mstar_comparison.png, with the "/" in a
relative basedir replaced by "_" (e.g. Constrained_Repositioning_NoSF_4panel_Mbh_Mstar_comparison.png)

Usage:
    python plot_Mbh_Mstar.py Constrained/Repositioning_NoSF Zooms/Repositioning_NoSF
    python plot_Mbh_Mstar.py Small_Uniform/Repositioning_NoSF --no-lenient
"""
import argparse
import os
import numpy as np
from multiprocessing import Pool

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt

import arepo_package
from LtU_get_property import get_particle_property_LTU
from Plot_observations_ratio import plot_obs_mass_ratios
from load_data_updated import Filepath, outputpath
from plot_2x2_growth import (RepoDir, h, redshifts, panels, models, boxes,
                             box_from_path, find_run)

# --- Change this here! --- #
# Lenient seeding runs (AGN, full stellar feedback) of each box, one per accretion model,
# relative to LenientPath. For the models in correctd_models, the run with "_correctd" appended
# (the corrected accretion radius d) is used instead when it exists.
LenientPath = '/standard/torrey-group/jkho/LtU_Accretion'
lenient_runs = {
    "Constrained":    "Constrained/lenient/{model}_constrained_AGN_stellar_lenient",
    "Zooms":          "Zoom/lenient/{model}_zoom_AGN_stellar_lenient",
    "Low_mass_seeds": "Small_Uniform/lenient/{model}_lowmass_AGN_stellar_lenient",
}
correctd_models = ("FF", "modFF")

# Panel the lenient runs go in
lenient_panel = "AGN_S"

def lenient_run(Box, model):
    """Lenient run directory of this box and model, the _correctd one if there is one."""
    run = os.path.join(LenientPath, lenient_runs[Box].format(model=model))
    if model in correctd_models and os.path.isdir(run + "_correctd"):
        return run + "_correctd"
    return run

# -------------------------------------------------------
# Most massive BH and the stellar mass of its subhalo
# -------------------------------------------------------

def host_subhalo(basePath, z, k, name):
    """Subhalo holding BH particle k of the snapshot nearest z (-1 if none). Particles are stored
    by FoF group, then by subhalo within the group, with the group's unbound fuzz last."""

    groups = arepo_package.get_group_property(basePath, ['GroupLenType', 'GroupFirstSub', 'GroupNsubs'], z)[0]
    if groups['count'] == 0:
        print(f"{name}: No FoF groups at z = {z}!", flush = True)
        return -1, None

    group_len = groups['GroupLenType'][:, 5]
    group_ends = np.cumsum(group_len)
    if k >= group_ends[-1]:
        print(f"{name}: Most massive BH is in no FoF group at z = {z}!", flush = True)
        return -1, None
    g = np.searchsorted(group_ends, k, side='right')

    first, nsubs = groups['GroupFirstSub'][g], groups['GroupNsubs'][g]
    if nsubs == 0:
        print(f"{name}: Host FoF group of the most massive BH has no subhalos at z = {z}!", flush = True)
        return -1, None

    subs = arepo_package.get_subhalo_property(basePath, ['SubhaloLenType', 'SubhaloMassType', 'SubhaloBHMass'], z)[0]

    local = k - (group_ends[g] - group_len[g]) # Index of the BH within its group
    sub_ends = np.cumsum(subs['SubhaloLenType'][first:first + nsubs, 5])
    j = np.searchsorted(sub_ends, local, side='right')
    if j >= nsubs:
        print(f"{name}: Most massive BH is in its group's fuzz, in no subhalo at z = {z}!", flush = True)
        return -1, None

    return first + j, subs

def load_run(task):
    """Most massive BH's mass and its host subhalo's stellar mass [Msun] at each redshift."""

    key, model, rundir = task
    basePath = os.path.join(rundir, outputpath) + "/"
    name = os.path.basename(rundir)
    print(f"  Loading: {rundir}", flush = True)

    out = {q: np.full(len(redshifts), np.nan) for q in ["mass", "mstar"]}

    if not os.path.isdir(basePath) or not any(n.startswith('groups') for n in os.listdir(basePath)):
        print(f"{name}: No group catalogs in {basePath}, filling with NaNs!", flush = True)
        return key, model, out

    for i, z in enumerate(redshifts):

        BH_Mass,zout = get_particle_property_LTU(basePath,'BH_Mass',p_type=5, desired_redshift=z)

        if (BH_Mass.shape == (1,)) and (BH_Mass[0]) == 0 or (np.abs(zout - z) > 1):
            print(f"{name}: Appending NaNs at z = {z}!", flush = True)
            continue

        k = np.argmax(BH_Mass)
        out["mass"][i] = BH_Mass[k] * 1e10 / h

        s, subs = host_subhalo(basePath, z, k, name)
        if s < 0:
            continue

        # The host's BH mass includes this BH, unless the snapshot isn't in group order
        if subs['SubhaloBHMass'][s] < BH_Mass[k] * (1 - 1e-4):
            print(f"{name}: Subhalo {s} has less BH mass than the most massive BH at z = {z}, "
                  f"snapshot may not be in group order, no stellar mass!", flush = True)
            continue

        out["mstar"][i] = subs['SubhaloMassType'][s, 4] * 1e10 / h

    return key, model, out

def load_box(Box, basedir, nproc, lenient):

    tasks = [(label, model, find_run(basedir, label, model))
             for label in panels for model in models]
    if lenient:
        tasks += [("lenient", model, lenient_run(Box, model)) for model in models]

    data = {key: {} for key in list(panels) + ["lenient"]}
    with Pool(processes=min(nproc, len(tasks))) as pool:
        for key, model, out in pool.imap_unordered(load_run, tasks):
            data[key][model] = out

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
        axs[i,j].legend(fontsize=13, loc='upper right')

    axs[0,0].text(0.4,0.15,boxes[Box]['halo_label'],size=18,transform=axs[0,0].transAxes)
    axs[0,0].text(0.4,0.05,boxes[Box]['seed_label'],size=18,transform=axs[0,0].transAxes)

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
    parser.add_argument("--outdir", default=os.path.join(RepoDir, "Plots", "Referee_plots", "Mbh_Mstar"),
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
        outname = os.path.join(args.outdir, f"{name.replace(os.sep, '_')}_4panel_Mbh_Mstar_comparison.png")

        print(f"### {Box}: {basedir} → {outname} ({nproc} processes)", flush = True)
        data = load_box(Box, basedir, nproc, args.lenient)
        plot_box(Box, data, outname)

    print("All plots done.", flush = True)
