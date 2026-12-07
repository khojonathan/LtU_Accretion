"""
Read the most massive BH's properties against redshift from the 12 strict runs
{Bondi,FF,modFF}_{AGN,noAGN}_{stellar,lowstellar}_strict*/output/ in each base directory, and
save them to output/{basedir}.hdf5 ("/" in a relative basedir replaced by "_", e.g.
output/Constrained_Repositioning_NoSF.hdf5). plot_2x2_growth.py and plot_Mbh_Mstar.py plot from
these files with read_box(), so the simulations only need to be read once.

Layout:
    /Redshifts
    /{AGN_S,AGN_NS,NAGN_S,NAGN_NS}/{Bondi,FF,modFF}/   (attrs: run = the run directory)
        Masses                 BH mass [Msun]
        Mdots                  BH accretion rate [Msun/Gyr]
        Accretion_growth       BH_CumMassGrowth_QM + BH_CumMassGrowth_RM [Msun] (no seed mass)
        Edd                    Eddington accretion rate [Msun/Gyr]
        Progs                  BH_Progs
        HostHaloStellarMasses  stellar mass of the subhalo holding the BH [Msun]
        HostHaloSFR            SFR of that subhalo [Msun/yr]
        HostGroupStellarMasses stellar mass of the FoF group holding the BH [Msun]
NaN (0 for Progs) where a run has no BHs or no snapshot near that redshift.

The host FoF group and subhalo are found from the BH's place in the snapshot, which is stored in
FoF group and then subhalo order, so they hold the most massive BH even when there are many BHs.

Usage (on a compute node; see submit_load_data.sh):
    python load_data_updated.py                          # the Repositioning_NoSF runs of the three ICs
    python load_data_updated.py Constrained/Repositioning Zooms/Repositioning_NoSF
"""
import argparse
import os
from glob import glob
from multiprocessing import Pool

import h5py
import numpy as np

from LtU_get_property import get_particle_property_LTU
import arepo_package as arepo_package

# -------------------------------------------------------
# Paths and run definitions
# -------------------------------------------------------

Filepath = '/project/torrey-group/jkho/LtU_accretion'
outputpath = 'output'

RepoDir = os.path.dirname(os.path.abspath(__file__))
datadir = os.path.join(RepoDir, "output")

# Base directories read when none are given
default_basedirs = ["Constrained/Repositioning_NoSF", "Zooms/Repositioning_NoSF", "Small_Uniform/Repositioning_NoSF"]

# Redshifts
redshifts = np.arange(20, 5, -1)
h = 0.6774

# HDF5 group of each set of runs, and the run name prefix: {model}_{AGN}_{stellar}_strict*
panel_runs = {"AGN_S": "AGN_stellar", "AGN_NS": "AGN_lowstellar",
              "NAGN_S": "noAGN_stellar", "NAGN_NS": "noAGN_lowstellar"}
group_labels = list(panel_runs)
subnames = ["Bondi", "FF", "modFF"]

fields = ["Masses", "Mdots", "Accretion_growth", "Edd", "Progs", "HostHaloStellarMasses", "HostHaloSFR",
          "HostGroupStellarMasses"]

# -------------------------------------------------------
# Paths of base directories and their data files
# -------------------------------------------------------

def resolve(arg):
    """Absolute base directory of a command line argument, and its name relative to Filepath
    (or its last part if it's elsewhere)."""
    basedir = os.path.normpath(os.path.join(Filepath, arg)) # Unchanged if already absolute
    name = os.path.relpath(basedir, Filepath) if basedir.startswith(Filepath + os.sep) else os.path.basename(basedir)
    return basedir, name

def data_file(arg):
    """output/{basedir}.hdf5 of a base directory."""
    return os.path.join(datadir, f"{resolve(arg)[1].replace(os.sep, '_')}.hdf5")

def find_run(basedir, label, model):
    """The one run directory for this group and accretion model in basedir."""
    pattern = os.path.join(basedir, f"{model}_{panel_runs[label]}_strict*")
    matches = sorted(d for d in glob(pattern) if os.path.isdir(d))
    if len(matches) != 1:
        raise SystemExit(f"Expected one run matching {pattern}, found {len(matches)}: {matches}")
    return matches[0]

# -------------------------------------------------------
# Host subhalo of a BH
# -------------------------------------------------------

def host_group(basePath, z, k, BH_Mass_k, group_fields, name=""):
    """Index of the FoF group holding BH particle k (BH_Mass_k in code units) of the snapshot nearest
    z, and the group catalog with group_fields (plus GroupLenType and GroupBHMass); (-1, None) if
    it's in no group. Particles are stored by FoF group, with the particles in no group last."""

    groups = arepo_package.get_group_property(basePath, sorted({'GroupLenType', 'GroupBHMass', *group_fields}), z)[0]
    if groups['count'] == 0:
        print(f"{name}: No FoF groups at z = {z}!", flush = True)
        return -1, None

    group_ends = np.cumsum(groups['GroupLenType'][:, 5].astype(np.int64)) # Unsigned in the catalog
    if k >= group_ends[-1]:
        print(f"{name}: Most massive BH is in no FoF group at z = {z}!", flush = True)
        return -1, None
    g = np.searchsorted(group_ends, k, side='right')

    # The host's BH mass includes this BH, unless the snapshot isn't in group order
    if groups['GroupBHMass'][g] < BH_Mass_k * (1 - 1e-4):
        print(f"{name}: FoF group {g} has less BH mass than the most massive BH at z = {z}, "
              f"snapshot may not be in group order, no host!", flush = True)
        return -1, None

    return g, groups

def host_subhalo(basePath, z, k, BH_Mass_k, sub_fields, name="", group=None):
    """Index of the subhalo holding BH particle k (BH_Mass_k in code units) of the snapshot nearest
    z, and the subhalo catalog with sub_fields (plus SubhaloLenType and SubhaloBHMass); (-1, None) if
    it's in no subhalo. Particles are stored by FoF group, then by subhalo within the group, with
    the group's unbound fuzz last. group is host_group()'s (g, groups) if it's already been found,
    with GroupFirstSub and GroupNsubs among its fields."""

    g, groups = group if group is not None else host_group(basePath, z, k, BH_Mass_k, ['GroupFirstSub', 'GroupNsubs'], name)
    if g < 0:
        return -1, None

    first, nsubs = groups['GroupFirstSub'][g], groups['GroupNsubs'][g]
    if nsubs == 0:
        print(f"{name}: Host FoF group of the most massive BH has no subhalos at z = {z}!", flush = True)
        return -1, None

    subs = arepo_package.get_subhalo_property(basePath, sorted({'SubhaloLenType', 'SubhaloBHMass', *sub_fields}), z)[0]

    local = k - groups['GroupLenType'][:g, 5].astype(np.int64).sum() # Index of the BH within its group
    sub_ends = np.cumsum(subs['SubhaloLenType'][first:first + nsubs, 5].astype(np.int64))
    j = np.searchsorted(sub_ends, local, side='right')
    if j >= nsubs:
        print(f"{name}: Most massive BH is in its group's fuzz, in no subhalo at z = {z}!", flush = True)
        return -1, None
    s = first + j

    # The host's BH mass includes this BH, unless the snapshot isn't in group order
    if subs['SubhaloBHMass'][s] < BH_Mass_k * (1 - 1e-4):
        print(f"{name}: Subhalo {s} has less BH mass than the most massive BH at z = {z}, "
              f"snapshot may not be in group order, no host!", flush = True)
        return -1, None

    return s, subs

# -------------------------------------------------------
# Load one simulation across redshifts (runs in a worker)
# -------------------------------------------------------

def process_sim(task):

    key, label, subname, rundir = task
    name = os.path.basename(rundir)
    print(f"  Loading: {rundir}", flush = True)

    basePath = os.path.join(rundir, outputpath) + "/"

    data = {f: np.full(len(redshifts), np.nan) for f in fields}
    data["Progs"] = np.zeros(len(redshifts), dtype=int)

    # Simulations without group catalogs yet (e.g. not run) get all-NaN entries
    if not os.path.isdir(basePath) or not any('groups' in n for n in os.listdir(basePath)):
        print(f"{name}: No group catalogs in {basePath}, filling with NaNs!", flush = True)
        return key, label, subname, rundir, data

    for i, z in enumerate(redshifts):

        BH_Mass,zout  = get_particle_property_LTU(basePath,'BH_Mass',p_type=5, desired_redshift=z)

        if (BH_Mass.shape == (1,)) and (BH_Mass[0]) == 0 or (np.abs(zout - z) > 1):
            print(f"{name}: Appending NaNs at z = {z}!", flush = True)
            continue

        BH_Mdot,zout  = get_particle_property_LTU(basePath,'BH_Mdot',p_type=5, desired_redshift=z)
        BH_QM,zout    = get_particle_property_LTU(basePath,'BH_CumMassGrowth_QM',p_type=5, desired_redshift=z)
        BH_RM,zout    = get_particle_property_LTU(basePath,'BH_CumMassGrowth_RM',p_type=5, desired_redshift=z)
        BH_Edd,zout   = get_particle_property_LTU(basePath,'BH_MdotEddington',p_type=5, desired_redshift=z)
        BH_Progs,zout = get_particle_property_LTU(basePath,'BH_Progs',p_type=5, desired_redshift=z)

        k = np.argmax(BH_Mass)

        data["Masses"][i] = BH_Mass[k] * 1e10 / h
        data["Mdots"][i] = BH_Mdot[k] * 1e10 / 0.978
        data["Accretion_growth"][i] = (BH_QM[k] + BH_RM[k]) * 1e10 / h
        data["Edd"][i] = BH_Edd[k] * 1e10 / 0.978
        data["Progs"][i] = BH_Progs[k]

        g, groups = host_group(basePath, z, k, BH_Mass[k], ['GroupFirstSub', 'GroupNsubs', 'GroupMassType'], name)
        if g >= 0:
            data["HostGroupStellarMasses"][i] = groups['GroupMassType'][g, 4] * 1e10 / h

        s, subs = host_subhalo(basePath, z, k, BH_Mass[k], ['SubhaloMassType', 'SubhaloSFR'], name, group=(g, groups))
        if s >= 0:
            data["HostHaloStellarMasses"][i] = subs['SubhaloMassType'][s, 4] * 1e10 / h
            data["HostHaloSFR"][i] = subs['SubhaloSFR'][s]

    return key, label, subname, rundir, data

# -------------------------------------------------------
# Reading the saved files (used by the plotting scripts)
# -------------------------------------------------------

def read_box(arg, zs=None):
    """{group label: {model: {field: array}}} from the data file of base directory arg, at the
    redshifts zs (default: all saved ones)."""
    fname = data_file(arg)
    if not os.path.isfile(fname):
        raise SystemExit(f"No {fname}: run load_data_updated.py {arg} first (submit_load_data.sh)!")
    with h5py.File(fname, 'r') as f:
        saved = f['Redshifts'][:]
        if zs is None:
            idx = np.arange(len(saved))
        else:
            missing = [z for z in zs if not np.any(np.isclose(saved, z))]
            if missing:
                raise SystemExit(f"{fname} has no data at z = {missing}, rerun load_data_updated.py {arg}!")
            idx = np.array([np.flatnonzero(np.isclose(saved, z))[0] for z in zs])
        return {label: {model: {fld: f[label][model][fld][:][idx] for fld in f[label][model]}
                        for model in f[label]}
                for label in group_labels}

# -------------------------------------------------------
# Run all simulations in parallel, then write output
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Read the most massive BH's properties from the 12 strict runs in each base directory.")
    parser.add_argument("basedirs", nargs="*", default=default_basedirs,
                        help="Directories holding the 12 runs, absolute or relative to Filepath (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(datadir, exist_ok=True)

    # One task per (base directory, group, accretion model) simulation
    tasks = []
    for arg in args.basedirs:
        basedir = resolve(arg)[0]
        if not os.path.isdir(basedir):
            raise SystemExit(f"No such directory: {basedir}")
        tasks += [(arg, label, subname, find_run(basedir, label, subname))
                  for label in group_labels for subname in subnames]

    # Size the pool from the Slurm allocation, not the whole node
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", len(os.sched_getaffinity(0))))
    print(f"### Running {len(tasks)} simulations on {nproc} processes", flush = True)

    results = {arg: {label: {} for label in group_labels} for arg in args.basedirs}

    with Pool(processes=min(nproc, len(tasks))) as pool:
        for n, (arg, label, subname, rundir, data) in enumerate(pool.imap_unordered(process_sim, tasks), 1):
            results[arg][label][subname] = (rundir, data)
            print(f"### Finished {arg}/{label}/{subname} ({n}/{len(tasks)})", flush = True)

    # -------------------------------------------------------
    # Write output HDF5 files (parent process only)
    # -------------------------------------------------------

    for arg in args.basedirs:

        outname = data_file(arg)
        print(f"\n### Writing output for {arg} → {outname}",flush = True)

        with h5py.File(outname, "w") as hf:
            hf.attrs['basedir'] = resolve(arg)[0]
            hf.create_dataset("Redshifts", data=redshifts)
            for label in group_labels:
                label_group = hf.create_group(label)
                for subname in subnames:
                    rundir, data = results[arg][label][subname]
                    subgroup = label_group.create_group(subname)
                    subgroup.attrs['run'] = rundir
                    for name, values in data.items():
                        subgroup.create_dataset(name, data=values)

        print(f"### Finished writing {outname}\n", flush = True)

    print("\nAll base directories completed successfully.", flush = True)
