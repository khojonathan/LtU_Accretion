"""
Read the mean gas density around the most massive BH inside two radii, against redshift, from
the 12 strict runs {Bondi,FF,modFF}_{AGN,noAGN}_{stellar,lowstellar}_strict*/output/ in each base
directory (e.g. the _Repo_NoSF runs in Constrained/Repositioning_NoSF):

  R_acc  the ff/modff accretion radius. These runs are built with MULTFILUID_SINK_FIXED_ACCRETION_RADIUS,
         so Arepo sets SinkKernelRadius = SinkAccretionScaleRadius / a (comoving code units), i.e.
         SinkAccretionScaleRadius is a physical length in code units, kpc/h, and
         R_acc = SinkAccretionScaleRadius / h physical kpc (0.576 / 0.6774 = 0.85 kpc for the
         Repositioning_NoSF runs). It is read from the ff and modff runs' used-parameter files,
         which must all agree, and the same R_acc is used for the Bondi runs, which have no
         accretion radius of their own.
  h_BH   the BH's kernel, BH_Hsml.

The mean density inside radius R is the gas mass of the cells whose centres are within R of the
BH, divided by 4/3 pi R^3 [Msun / physical kpc^3]. Distances wrap around the periodic box.
For the ff and modff runs the BH's SinkKernelRadius from the snapshot is saved too, and a warning
is printed wherever it differs from R_acc by more than 1% (the code only grows it past R_acc when
no gas at all is inside).

Saves output/Temps/{basedir}_rho_Racc_kernel.hdf5 ("/" in a relative basedir replaced by "_",
e.g. output/Temps/Constrained_Repositioning_NoSF_rho_Racc_kernel.hdf5), which
plot_rho_Racc_kernel.py plots from with read_rho().

Layout:
    attrs: basedir, SinkAccretionScaleRadius [physical kpc/h], R_acc_pkpc [physical kpc], z_tol
    /Redshifts
    /{AGN_S,AGN_NS,NAGN_S,NAGN_NS}/{Bondi,FF,modFF}/   (attrs: run = the run directory)
        z_snapshot        redshift of the snapshot used
        bh_mass           mass of the most massive BH [Msun]
        hsml, R_acc       the two radii [physical kpc]
        SinkKernelRadius  the BH's SinkKernelRadius [physical kpc] (NaN for Bondi)
        N_in_hsml, N_in_Racc   gas cells inside each radius
        M_in_hsml, M_in_Racc   gas mass inside each radius [Msun]
        rho_hsml, rho_Racc     mean gas density inside each radius [Msun / physical kpc^3]
NaN where a run has no BHs or no snapshot within z_tol of that redshift.

Usage (on a compute node; see submit_load_rho_Racc_kernel.sh):
    python load_rho_Racc_kernel.py                                  # Constrained/Repositioning_NoSF
    python load_rho_Racc_kernel.py Constrained/Repositioning_NoSF Zooms/Repositioning_NoSF
"""
import argparse
import os
from multiprocessing import Pool

import h5py
import numpy as np

import illustris_python.illustris_python as il
from load_data_updated import outputpath, resolve, find_run, group_labels, subnames
from load_BH_position_stochasticity import header_of, units, periodic_offset, read_params
from load_gas_T_rho import snapshot_redshifts

# -------------------------------------------------------
# Settings
# -------------------------------------------------------

default_basedirs = ["Constrained/Repositioning_NoSF"]

redshifts = np.arange(20, 5, -1) # As in load_data_updated.py
z_tol = 0.5                      # Largest |z_snapshot - z| for a snapshot to stand in for redshift z

sink_models = ("FF", "modFF")    # Runs whose used parameters set SinkAccretionScaleRadius

RepoDir = os.path.dirname(os.path.abspath(__file__))
datadir = os.path.join(RepoDir, "output", "Temps")

fields = ["z_snapshot", "bh_mass", "hsml", "R_acc", "SinkKernelRadius",
          "N_in_hsml", "N_in_Racc", "M_in_hsml", "M_in_Racc", "rho_hsml", "rho_Racc"]

def data_file(arg):
    """output/Temps/{basedir}_rho_Racc_kernel.hdf5 of a base directory."""
    return os.path.join(datadir, f"{resolve(arg)[1].replace(os.sep, '_')}_rho_Racc_kernel.hdf5")

# -------------------------------------------------------
# The accretion radius
# -------------------------------------------------------

def sink_scale_radius(basedir):
    """SinkAccretionScaleRadius [physical kpc/h] and HubbleParam of the ff and modff runs in basedir,
    which must all agree."""
    values = {}
    for label in group_labels:
        for model in sink_models:
            rundir = find_run(basedir, label, model)
            p = read_params(rundir)
            if 'SinkAccretionScaleRadius' not in p or 'HubbleParam' not in p:
                raise SystemExit(f"No SinkAccretionScaleRadius or HubbleParam in the used-parameter file of {rundir}!")
            values[rundir] = (float(p['SinkAccretionScaleRadius']), float(p['HubbleParam']))
    if len(set(values.values())) != 1:
        raise SystemExit(f"The ff/modff runs in {basedir} differ in (SinkAccretionScaleRadius, HubbleParam): {values}")
    return next(iter(values.values()))

# -------------------------------------------------------
# Gas around the BH
# -------------------------------------------------------

def bh_has_field(basePath, snap, field):
    """Whether the snapshot's BHs have this field, looked up in the first file holding BHs
    (where illustris_python looks for it)."""
    nfiles = header_of(basePath, snap)['NumFilesPerSnapshot']
    for i in range(nfiles):
        with h5py.File(il.snapshot.snapPath(basePath, snap, i), 'r') as f:
            if 'PartType5' in f:
                return field in f['PartType5']
    return False

def extract_snapshot(basePath, snap, scale):
    """Gas mass and mean density inside R_acc and inside the kernel of the most massive BH.
    None if the snapshot has no BHs."""

    hd = header_of(basePath, snap)
    length, mass = units(hd)           # ckpc/h → physical kpc, 1e10 Msun/h → Msun
    BoxSize = hd['BoxSize'] * length
    R_acc = scale / hd['HubbleParam']  # physical kpc/h → physical kpc

    bh_fields = ['BH_Mass', 'BH_Hsml', 'Coordinates']
    if bh_has_field(basePath, snap, 'SinkKernelRadius'):
        bh_fields.append('SinkKernelRadius')

    bh = il.snapshot.loadSubset(basePath, snap, 5, fields=bh_fields)
    if bh['count'] == 0:
        return None

    k = np.argmax(bh['BH_Mass'])
    bh_pos = bh['Coordinates'][k] * length
    hsml = bh['BH_Hsml'][k] * length
    r_max = max(hsml, R_acc)

    # Gas cells within r_max of the BH, one file at a time
    near_r, near_m = [], []
    for i in range(hd['NumFilesPerSnapshot']):
        with h5py.File(il.snapshot.snapPath(basePath, snap, i), 'r') as f:
            if 'PartType0' not in f or f['Header'].attrs['NumPart_ThisFile'][0] == 0:
                continue
            g = f['PartType0']
            r = np.linalg.norm(periodic_offset(g['Coordinates'][:] * length, bh_pos, BoxSize), axis=1)
            idx = np.flatnonzero(r < r_max)
            if len(idx) == 0:
                continue
            near_r.append(r[idx])
            near_m.append(g['Masses'][:][idx] * mass)

    r = np.concatenate(near_r) if near_r else np.empty(0)
    m = np.concatenate(near_m) if near_m else np.empty(0)

    in_hsml = r < hsml
    in_Racc = r < R_acc
    M_in_hsml = np.sum(m[in_hsml])
    M_in_Racc = np.sum(m[in_Racc])

    return {
        'z_snapshot':       hd['Redshift'],
        'bh_mass':          bh['BH_Mass'][k] * mass,
        'hsml':             hsml,
        'R_acc':            R_acc,
        'SinkKernelRadius': bh['SinkKernelRadius'][k] * length if 'SinkKernelRadius' in bh else np.nan,
        'N_in_hsml':        np.count_nonzero(in_hsml),
        'N_in_Racc':        np.count_nonzero(in_Racc),
        'M_in_hsml':        M_in_hsml,
        'M_in_Racc':        M_in_Racc,
        'rho_hsml':         M_in_hsml / (4/3 * np.pi * hsml**3),  # Msun / physical kpc^3
        'rho_Racc':         M_in_Racc / (4/3 * np.pi * R_acc**3), # Msun / physical kpc^3
    }

def process_run(task):
    """[redshift] arrays of each field for one run (runs in a worker)."""

    arg, label, model, rundir, scale = task
    name = os.path.basename(rundir)
    basePath = os.path.join(rundir, outputpath)
    print(f"  Loading: {rundir}", flush = True)

    data = {fld: np.full(len(redshifts), np.nan) for fld in fields}
    snapz = snapshot_redshifts(basePath)

    for i, z in enumerate(redshifts):
        snap = min(snapz, key=lambda n: abs(snapz[n] - z)) if snapz else None
        if snap is None or abs(snapz[snap] - z) > z_tol:
            print(f"{name}: No snapshot at z = {z}, leaving it NaN!", flush = True)
            continue
        rec = extract_snapshot(basePath, snap, scale)
        if rec is None:
            print(f"{name}: No BHs at z = {z}, leaving it NaN!", flush = True)
            continue
        for fld in fields:
            data[fld][i] = rec[fld]

        if np.isfinite(rec['SinkKernelRadius']) and abs(rec['SinkKernelRadius'] / rec['R_acc'] - 1) > 0.01:
            print(f"{name}: SinkKernelRadius = {rec['SinkKernelRadius']:.3f} kpc but R_acc = {rec['R_acc']:.3f} kpc "
                  f"at z = {z}!", flush = True)
        if rec['N_in_Racc'] == 0:
            print(f"{name}: No gas cells inside R_acc at z = {z}, rho_Racc = 0", flush = True)

    return arg, label, model, rundir, data

# -------------------------------------------------------
# Reading the saved files (used by plot_rho_Racc_kernel.py)
# -------------------------------------------------------

def read_rho(arg, zs=None):
    """{group label: {model: {field: array}}} from the data file of base directory arg, at the
    redshifts zs (default: all saved ones), and R_acc [physical kpc]."""
    fname = data_file(arg)
    if not os.path.isfile(fname):
        raise SystemExit(f"No {fname}: run load_rho_Racc_kernel.py {arg} first (submit_load_rho_Racc_kernel.sh)!")
    with h5py.File(fname, 'r') as f:
        saved = f['Redshifts'][:]
        if zs is None:
            idx = np.arange(len(saved))
        else:
            missing = [z for z in zs if not np.any(np.isclose(saved, z))]
            if missing:
                raise SystemExit(f"{fname} has no data at z = {missing}, rerun load_rho_Racc_kernel.py {arg}!")
            idx = np.array([np.flatnonzero(np.isclose(saved, z))[0] for z in zs])
        data = {label: {model: {fld: f[label][model][fld][:][idx] for fld in f[label][model]}
                        for model in f[label]}
                for label in group_labels}
        return data, float(f.attrs['R_acc_pkpc'])

# -------------------------------------------------------
# Command line
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Read the mean gas density inside the ff/modff accretion radius and inside "
                                                 "the BH kernel for plot_rho_Racc_kernel.py.")
    parser.add_argument("basedirs", nargs="*", default=default_basedirs,
                        help="Directories holding the 12 runs, absolute or relative to Filepath (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(datadir, exist_ok=True)

    # One task per (base directory, group, accretion model) run
    tasks, radii = [], {}
    for arg in args.basedirs:
        basedir = resolve(arg)[0]
        if not os.path.isdir(basedir):
            raise SystemExit(f"No such directory: {basedir}")
        radii[arg] = sink_scale_radius(basedir)
        scale, h = radii[arg]
        print(f"### {basedir}: SinkAccretionScaleRadius = {scale} kpc/h → R_acc = {scale / h:.3f} physical kpc", flush = True)
        tasks += [(arg, label, model, find_run(basedir, label, model), scale)
                  for label in group_labels for model in subnames]

    # Size the pool from the Slurm allocation, not the whole node
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", len(os.sched_getaffinity(0))))
    print(f"### Reading {len(tasks)} runs with {nproc} processes", flush = True)

    results = {arg: {label: {} for label in group_labels} for arg in args.basedirs}
    with Pool(processes=max(1, min(nproc, len(tasks)))) as pool:
        for n, (arg, label, model, rundir, data) in enumerate(pool.imap_unordered(process_run, tasks), 1):
            results[arg][label][model] = (rundir, data)
            print(f"### Finished {arg}/{label}/{model} ({n}/{len(tasks)})", flush = True)

    for arg in args.basedirs:
        outname = data_file(arg)
        scale, h = radii[arg]
        print(f"### Writing {outname}", flush = True)
        with h5py.File(outname, "w") as hf:
            hf.attrs['basedir'] = resolve(arg)[0]
            hf.attrs['SinkAccretionScaleRadius'] = scale
            hf.attrs['R_acc_pkpc'] = scale / h
            hf.attrs['z_tol'] = z_tol
            hf.create_dataset("Redshifts", data=redshifts)
            for label in group_labels:
                label_group = hf.create_group(label)
                for model in subnames:
                    rundir, data = results[arg][label][model]
                    grp = label_group.create_group(model)
                    grp.attrs['run'] = rundir
                    for fld, values in data.items():
                        grp.create_dataset(fld, data=values)

    print("### Done, plot with plot_rho_Racc_kernel.py", flush = True)
