"""
Read the total and stellar mass of the most massive halo against redshift from the fiducial
Bondi, AGN + full stellar feedback run of each IC (Bondi_AGN_stellar_strict_Repo_NoSF in
{Constrained,Zooms,Small_Uniform}/Repositioning_NoSF) and from the Weinberger et al. (2025) run
plotted for comparison, and save them to output/halo_growth_histories_{run}.hdf5 (e.g.
output/halo_growth_histories_Bondi_AGN_stellar_strict_Repo_NoSF.hdf5) for plot_halo_growth.py.
This is store_halo_history_data.py redone for the NoSF runs.

The most massive halo is the most massive FoF group. Two sets of its masses are saved, one for each
version of the figure:
  - FoF:     the group's GroupMass and GroupMassType[:, 4]
  - SUBFIND: SubhaloMass and SubhaloMassType[:, 4] of its central subhalo (GroupFirstSub)
As in store_halo_history_data.py, FoF groups with a low-resolution (type 2) DM mass of 1% or more of
their high-resolution (type 1) DM mass are skipped first. Only the zooms (the Medium halo IC and the
Weinberger et al. run) hold type 2 particles, so the cut does nothing in the uniform boxes.

A redshift with no group catalog within z_tol of it, e.g. because the run hasn't got there yet,
is saved as NaN. Each run also gets a 'finished' attribute, which is True once the run has a group
catalog at the lowest redshift (z = 6). plot_halo_growth.py leaves out unfinished runs, so rerun
this script when a run finishes (e.g. Small_Uniform's Bondi_AGN_stellar_strict_Repo_NoSF, which
has no outputs yet) to add its line to the figure.

Layout:
    /redshift
    /{large,medium,small,weinberger}/   (attrs: run = run directory, finished)
        HaloMass                    GroupMass of the most massive FoF group [Msun]
        StellarMass                 its stellar mass, GroupMassType[:, 4] [Msun]
        CentralSubhaloMass          SubhaloMass of that group's central subhalo [Msun]
                                    (NaN if the group has no subhalos)
        CentralSubhaloStellarMass   its stellar mass, SubhaloMassType[:, 4] [Msun]
        SnapRedshift                redshift of the group catalog used (NaN if none)

Usage (on a compute node; see submit_halo_growth.sh):
    python load_halo_growth.py
    python load_halo_growth.py --run Bondi_AGN_lowstellar_strict_Repo_NoSF
    python load_halo_growth.py --small Low_mass_seeds/Repositioning
"""
import argparse
import os

import h5py
import numpy as np

import arepo_package
import illustris_python.illustris_python as il
from load_data_updated import h, outputpath, resolve

# -------------------------------------------------------
# Settings
# -------------------------------------------------------

RepoDir = os.path.dirname(os.path.abspath(__file__))
datadir = os.path.join(RepoDir, "output")

redshifts = np.arange(20, 5, -1) # As in store_halo_history_data.py
z_tol = 0.1                      # Largest |z_snapshot - z| for a group catalog to stand in for z

# Largest low-resolution to high-resolution DM mass ratio of a FoF group that is used
max_contamination = 0.01

# Datasets saved at each redshift, in the order most_massive_halo() returns them
datasets = ("HaloMass", "StellarMass", "CentralSubhaloMass", "CentralSubhaloStellarMass")

# Run read in each IC's base directory
default_run = "Bondi_AGN_stellar_strict_Repo_NoSF"

# The three ICs, with the base directory (absolute, or relative to Filepath) holding their run
ics = {
    "large":  "Constrained/Repositioning_NoSF",
    "medium": "Zooms/Repositioning_NoSF",
    "small":  "Small_Uniform/Repositioning_NoSF",
}

# Run directory of the Weinberger et al. (2025) setup, shown for comparison
weinberger_run = "/standard/torrey-group/jkho/LtU_Accretion/Rainer/FF_Rainer"

def data_file(run):
    """output/halo_growth_histories_{run}.hdf5 of the run read in each IC."""
    return os.path.join(datadir, f"halo_growth_histories_{run}.hdf5")

# -------------------------------------------------------
# Reading the simulations
# -------------------------------------------------------

def group_catalogs(basePath):
    """Snapshot numbers and redshifts of the group catalogs in basePath (empty if there are none)."""
    if not os.path.isdir(basePath) or not any(n.startswith('groups_') for n in os.listdir(basePath)):
        return np.array([], dtype=int), np.array([])
    return arepo_package.get_snapshot_redshift_correspondence(basePath)

def most_massive_halo(basePath, snap, name=""):
    """Total and stellar mass [Msun] of the most massive FoF group of snapshot snap that passes the
    contamination cut, then of its central subhalo (the datasets, in order); NaN where there is none."""

    masses = np.full(len(datasets), np.nan)

    groups = il.groupcat.loadHalos(basePath, snap, fields=['GroupMass', 'GroupMassType', 'GroupFirstSub', 'GroupNsubs'])
    if groups['count'] == 0:
        return masses

    mass_type = groups['GroupMassType']
    clean = np.flatnonzero(mass_type[:, 2] < max_contamination * mass_type[:, 1])
    if len(clean) == 0:
        return masses

    g = clean[np.argmax(groups['GroupMass'][clean])]
    masses[:2] = groups['GroupMass'][g] * 1e10 / h, mass_type[g, 4] * 1e10 / h

    # The central subhalo is the group's first one
    if groups['GroupNsubs'][g] == 0:
        print(f"{name}: Most massive FoF group has no subhalos in snapshot {snap}, NaN!", flush = True)
        return masses
    s = groups['GroupFirstSub'][g]

    subs = il.groupcat.loadSubhalos(basePath, snap, fields=['SubhaloMass', 'SubhaloMassType'])
    masses[2:] = subs['SubhaloMass'][s] * 1e10 / h, subs['SubhaloMassType'][s, 4] * 1e10 / h

    return masses

def load_run(name, rundir):
    """{dataset: array over redshifts} of a run (name only labels the log), and whether it has
    reached the lowest redshift."""

    basePath = os.path.join(rundir, outputpath) + "/"
    print(f"  Loading: {rundir}", flush = True)

    data = {d: np.full(len(redshifts), np.nan) for d in (*datasets, "SnapRedshift")}

    snaps, snap_zs = group_catalogs(basePath)
    if len(snaps) == 0:
        print(f"{name}: No group catalogs in {basePath} yet, filling with NaNs!", flush = True)
        return data, False

    for i, z in enumerate(redshifts):
        j = np.argmin(np.abs(snap_zs - z))
        if np.abs(snap_zs[j] - z) > z_tol:
            print(f"{name}: No group catalog near z = {z} (nearest is z = {snap_zs[j]:.2f}), NaN!", flush = True)
            continue

        data["SnapRedshift"][i] = snap_zs[j]
        for d, m in zip(datasets, most_massive_halo(basePath, snaps[j], name)):
            data[d][i] = m

    finished = bool(np.isfinite(data["SnapRedshift"][np.argmin(redshifts)]))
    if not finished:
        print(f"{name}: Hasn't reached z = {redshifts.min()} yet, plot_halo_growth.py will leave it out", flush = True)

    return data, finished

# -------------------------------------------------------
# Reading the saved file (used by plot_halo_growth.py)
# -------------------------------------------------------

def read_halo_growth(run=default_run):
    """Redshifts, and {IC or "weinberger": {dataset or "run"/"finished": value}} from data_file(run)."""
    fname = data_file(run)
    if not os.path.isfile(fname):
        raise SystemExit(f"No {fname}: run load_halo_growth.py --run {run} first (submit_halo_growth.sh)!")
    with h5py.File(fname, 'r') as f:
        zs = f['redshift'][:]
        runs = {key: {**{d: f[key][d][:] for d in f[key]},
                      "run": f[key].attrs['run'], "finished": bool(f[key].attrs['finished'])}
                for key in f if key != 'redshift'}
    return zs, runs

# -------------------------------------------------------
# Command line
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Read the total and stellar mass of the most massive FoF group and its central subhalo against redshift in each IC.")
    parser.add_argument("--run", default=default_run,
                        help="Run read in each IC's base directory (default: %(default)s)")
    for key, basedir in ics.items():
        parser.add_argument(f"--{key}", default=basedir,
                            help=f"Base directory of the {key} halo IC, absolute or relative to Filepath (default: %(default)s)")
    parser.add_argument("--weinberger", default=weinberger_run,
                        help="Run directory of the Weinberger et al. (2025) comparison run (default: %(default)s)")
    args = parser.parse_args()

    rundirs = {key: os.path.join(resolve(getattr(args, key))[0], args.run) for key in ics}
    rundirs["weinberger"] = args.weinberger

    for key, rundir in rundirs.items():
        if not os.path.isdir(rundir):
            raise SystemExit(f"No such run directory: {rundir}")

    os.makedirs(datadir, exist_ok=True)
    outname = data_file(args.run)

    results = {key: load_run(key, rundir) for key, rundir in rundirs.items()}

    print(f"\n### Writing {outname}", flush = True)
    with h5py.File(outname, "w") as f:
        f.create_dataset("redshift", data=redshifts)
        for key, (data, finished) in results.items():
            grp = f.create_group(key)
            grp.attrs['run'] = rundirs[key]
            grp.attrs['finished'] = finished
            for name, values in data.items():
                grp.create_dataset(name, data=values)

    print(f"### Finished writing {outname}", flush = True)
