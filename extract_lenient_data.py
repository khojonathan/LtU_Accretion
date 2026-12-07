#!/usr/bin/env python3
"""
Read the most massive BH's growth against redshift from the strict and lenient seeding runs
(AGN, full stellar feedback) of each IC, for the lenient vs strict seeding figure in
LtU_Accretion_Paper_Figs.ipynb and the lenient lines of plot_Mbh_Mstar.py.

Strict:  {model}_AGN_stellar_strict* in STRICT_BASEDIRS[box] (the Repositioning_NoSF runs)
Lenient: LENIENT_RUNS[box] in LenientPath, with the _correctd run used for the models in
         CORRECTD_MODELS when it exists (the corrected accretion radius d)

Saves OUTFILE with the layout of the earlier lenient_bh_growth*.hdf5 files, plus the stellar
masses of the BH's host subhalo and FoF group:
    /Redshifts
    /{box}/{strict,lenient}/{Bondi,FreeFall,modFreeFall}/   (attrs: run = the run directory)
        Mass             BH mass [Msun]
        Mdot             BH accretion rate [Msun/Gyr]
        QM_growth        BH_CumMassGrowth_QM [Msun]
        QM_energy        BH_CumEgyInjection_QM [code units]
        HostStellarMass       stellar mass of the subhalo holding the BH [Msun]
        HostGroupStellarMass  stellar mass of the FoF group holding the BH [Msun]
NaN where a run has no BHs or no snapshot near that redshift.

Usage (on a compute node; see submit_load_data.sh):
    python extract_lenient_data.py
"""
import os
from multiprocessing import Pool

import h5py
import numpy as np

from LtU_get_property import get_particle_property_LTU
from load_data_updated import (outputpath, datadir, redshifts, h, find_run,
                               host_group, host_subhalo, resolve)

# -------------------------
# Configuration
# -------------------------
OUTFILE = os.path.join(datadir, "lenient_bh_growth_correctd_repo.hdf5")

BOXES = ['Low_mass_seeds', 'Zooms', 'Constrained']

# Strict runs: base directory (relative to Filepath) holding {model}_AGN_stellar_strict*
STRICT_BASEDIRS = {
    'Low_mass_seeds': 'Small_Uniform/Repositioning_NoSF',
    'Zooms':          'Zooms/Repositioning_NoSF',
    'Constrained':    'Constrained/Repositioning_NoSF',
}

# Lenient runs, relative to LenientPath
LenientPath = '/standard/torrey-group/jkho/LtU_Accretion'
LENIENT_RUNS = {
    'Low_mass_seeds': 'Small_Uniform/lenient/{model}_lowmass_AGN_stellar_lenient',
    'Zooms':          'Zoom/lenient/{model}_zoom_AGN_stellar_lenient',
    'Constrained':    'Constrained/lenient/{model}_constrained_AGN_stellar_lenient',
}
CORRECTD_MODELS = ("FF", "modFF")

# Run name model → HDF5 group name
MODEL_NAMES = {"Bondi": "Bondi", "FF": "FreeFall", "modFF": "modFreeFall"}

MASS_CONV = 1e10 / h
MDOT_CONV = 1e10 / 0.978

DATASETS = ["Mass", "Mdot", "QM_growth", "QM_energy", "HostStellarMass", "HostGroupStellarMass"]

# -------------------------
# Run directories
# -------------------------
def lenient_run(box, model):
    """Lenient run directory of this box and model, the _correctd one if there is one."""
    run = os.path.join(LenientPath, LENIENT_RUNS[box].format(model=model))
    if model in CORRECTD_MODELS and os.path.isdir(run + "_correctd"):
        return run + "_correctd"
    return run

def strict_run(box, model):
    return find_run(resolve(STRICT_BASEDIRS[box])[0], "AGN_S", model)

# -------------------------
# Load one run across redshifts (runs in a worker)
# -------------------------
def load_run(task):

    box, mode, model, rundir = task
    name = os.path.basename(rundir)
    basePath = os.path.join(rundir, outputpath) + "/"
    print(f"  Loading: {rundir}", flush = True)

    out = {d: np.full(len(redshifts), np.nan) for d in DATASETS}

    if not os.path.isdir(basePath) or not any('groups' in n for n in os.listdir(basePath)):
        print(f"{name}: No group catalogs in {basePath}, filling with NaNs!", flush = True)
        return box, mode, model, rundir, out

    for i, z in enumerate(redshifts):

        BH_Mass,zout = get_particle_property_LTU(basePath,'BH_Mass',p_type=5,desired_redshift=z)

        if (BH_Mass.shape == (1,)) and (BH_Mass[0]) == 0 or (np.abs(zout - z) > 1):
            print(f"{name}: Appending NaNs at z = {z}!", flush = True)
            continue

        BH_Mdot = get_particle_property_LTU(basePath,'BH_Mdot',p_type=5,desired_redshift=z)[0]
        BH_QM   = get_particle_property_LTU(basePath,'BH_CumMassGrowth_QM',p_type=5,desired_redshift=z)[0]
        BH_QM_E = get_particle_property_LTU(basePath,'BH_CumEgyInjection_QM',p_type=5,desired_redshift=z)[0]

        k = np.argmax(BH_Mass)
        out["Mass"][i]      = BH_Mass[k] * MASS_CONV
        out["Mdot"][i]      = BH_Mdot[k] * MDOT_CONV
        out["QM_growth"][i] = BH_QM[k] * MASS_CONV
        out["QM_energy"][i] = BH_QM_E[k]

        g, groups = host_group(basePath, z, k, BH_Mass[k], ['GroupFirstSub', 'GroupNsubs', 'GroupMassType'], name)
        if g >= 0:
            out["HostGroupStellarMass"][i] = groups['GroupMassType'][g, 4] * MASS_CONV

        s, subs = host_subhalo(basePath, z, k, BH_Mass[k], ['SubhaloMassType'], name, group=(g, groups))
        if s >= 0:
            out["HostStellarMass"][i] = subs['SubhaloMassType'][s, 4] * MASS_CONV

    return box, mode, model, rundir, out

# -------------------------
# Reading the saved file (used by plot_Mbh_Mstar.py)
# -------------------------
def read_lenient(box, mode="lenient"):
    """{run name model: {dataset: array}} of one box and mode, and the redshifts."""
    if not os.path.isfile(OUTFILE):
        raise SystemExit(f"No {OUTFILE}: run extract_lenient_data.py first (submit_load_data.sh)!")
    with h5py.File(OUTFILE, 'r') as f:
        if box not in f:
            raise SystemExit(f"No {box} in {OUTFILE}, rerun extract_lenient_data.py!")
        grp = f[box][mode]
        return {model: {d: grp[MODEL_NAMES[model]][d][:] for d in grp[MODEL_NAMES[model]]}
                for model in MODEL_NAMES}, f['Redshifts'][:]

# -------------------------
# Main extraction
# -------------------------
def main():

    tasks = []
    for box in BOXES:
        for model in MODEL_NAMES:
            tasks.append((box, "strict", model, strict_run(box, model)))
            tasks.append((box, "lenient", model, lenient_run(box, model)))

    # Size the pool from the Slurm allocation, not the whole node
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", len(os.sched_getaffinity(0))))
    print(f"### Running {len(tasks)} simulations on {nproc} processes", flush = True)

    results = {}
    with Pool(processes=min(nproc, len(tasks))) as pool:
        for box, mode, model, rundir, out in pool.imap_unordered(load_run, tasks):
            results[box, mode, model] = (rundir, out)
            print(f"### Finished {box} | {mode} | {model}", flush = True)

    os.makedirs(datadir, exist_ok=True)
    with h5py.File(OUTFILE, "w") as f:

        # Save global metadata
        f.attrs['HubbleParam'] = h
        f.create_dataset("Redshifts", data=redshifts)

        for box in BOXES:
            for mode in ("strict", "lenient"):
                for model, model_name in MODEL_NAMES.items():
                    rundir, out = results[box, mode, model]
                    grp = f.create_group(f"{box}/{mode}/{model_name}")
                    grp.attrs['run'] = rundir
                    for d in DATASETS:
                        grp.create_dataset(d, data=out[d])

    print(f"\nSaved to {OUTFILE}", flush = True)


# -------------------------
# Run as script
# -------------------------
if __name__ == "__main__":
    main()
