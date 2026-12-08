"""
Read the gas and stars around the most massive BH against redshift from the 12 strict runs
{Bondi,FF,modFF}_{AGN,noAGN}_{stellar,lowstellar}_strict*/output/ in each base directory (e.g.
the _Repo_NoSF runs in Constrained/Repositioning_NoSF), inside two radii:

  R_acc  the ff/modff accretion radius. These runs are built with MULTFILUID_SINK_FIXED_ACCRETION_RADIUS,
         so Arepo sets SinkKernelRadius = SinkAccretionScaleRadius / a (comoving code units), i.e.
         SinkAccretionScaleRadius is a physical length in code units, kpc/h, and
         R_acc = SinkAccretionScaleRadius / h physical kpc (0.576 / 0.6774 = 0.85 kpc for the
         Repositioning_NoSF runs). It is read from the ff and modff runs' used-parameter files,
         which must all agree, and the same R_acc is used for the Bondi runs, which have no
         accretion radius of their own.
  h_BH   the BH's kernel, BH_Hsml.

Inside each radius: the gas mass of the cells whose centres are within it, and the mean gas
density, that mass divided by 4/3 pi R^3 [Msun / physical kpc^3]. Inside h_BH also the mean
temperature of the gas cells (unweighted, from InternalEnergy and ElectronAbundance, as in
load_gas_T_rho.py and plot_gas_T_rho.py). Inside R_acc also:
  - the stellar mass (PartType4 with GFM_StellarFormationTime > 0, i.e. without wind particles)
  - the SFR of the gas cells
  - the net gas inflow rate through the sphere, -sum(m v_r) / dr over the gas cells in the shell
    |r - R_acc| < shell_half R_acc (dr = 2 shell_half R_acc), with v_r the radial peculiar
    velocity relative to the mass-weighted mean velocity of the gas and stars inside R_acc.
    Positive means net inflow; the inflowing and outflowing parts are saved too. The Hubble flow
    across the sphere (H(z) R_acc < 3 km/s at z < 20) is left out.
Distances wrap around the periodic box.

For the ff and modff runs the BH's SinkKernelRadius from the snapshot is saved too, and a warning
is printed wherever it differs from R_acc by more than 1% (the code only grows it past R_acc when
no gas at all is inside).

Saves output/Temps/{basedir}_rho_Racc_kernel.hdf5 ("/" in a relative basedir replaced by "_",
e.g. output/Temps/Constrained_Repositioning_NoSF_rho_Racc_kernel.hdf5), which
plot_rho_Racc_kernel.py and plot_Racc_gas_budget.py plot from with read_rho().

Layout:
    attrs: basedir, SinkAccretionScaleRadius [physical kpc/h], R_acc_pkpc [physical kpc], z_tol, shell_half
    /Redshifts
    /{AGN_S,AGN_NS,NAGN_S,NAGN_NS}/{Bondi,FF,modFF}/   (attrs: run = the run directory)
        z_snapshot        redshift of the snapshot used
        bh_mass           mass of the most massive BH [Msun]
        hsml, R_acc       the two radii [physical kpc]
        SinkKernelRadius  the BH's SinkKernelRadius [physical kpc] (NaN for Bondi)
        N_in_hsml, N_in_Racc   gas cells inside each radius
        M_in_hsml, M_in_Racc   gas mass inside each radius [Msun]
        rho_hsml, rho_Racc     mean gas density inside each radius [Msun / physical kpc^3]
        T_hsml            mean temperature of the gas cells inside h_BH [K] (NaN if there are none)
        M_star_in_Racc    stellar mass inside R_acc [Msun]
        SFR_in_Racc       SFR of the gas inside R_acc [Msun/yr]
        Mdot_net_Racc     net gas inflow rate through R_acc [Msun/yr] (> 0 for inflow)
        Mdot_in_Racc, Mdot_out_Racc   its inflowing and outflowing parts [Msun/yr] (both >= 0)
        N_shell_Racc      gas cells in the shell the flux is measured in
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

from astropy import units as u

import illustris_python.illustris_python as il
from load_data_updated import outputpath, resolve, find_run, group_labels, subnames
from load_BH_position_stochasticity import header_of, units, periodic_offset, read_params
from load_gas_T_rho import snapshot_redshifts, XH, gamma, k_B, m_p

# -------------------------------------------------------
# Settings
# -------------------------------------------------------

default_basedirs = ["Constrained/Repositioning_NoSF"]

redshifts = np.arange(20, 5, -1) # As in load_data_updated.py
z_tol = 0.5                      # Largest |z_snapshot - z| for a snapshot to stand in for redshift z
shell_half = 0.1                 # Half-width of the flux shell around R_acc, as a fraction of R_acc

sink_models = ("FF", "modFF")    # Runs whose used parameters set SinkAccretionScaleRadius

kms_per_kpc_to_per_yr = (1 * u.km / u.s / u.kpc).to(1 / u.yr).value

RepoDir = os.path.dirname(os.path.abspath(__file__))
datadir = os.path.join(RepoDir, "output", "Temps")

fields = ["z_snapshot", "bh_mass", "hsml", "R_acc", "SinkKernelRadius",
          "N_in_hsml", "N_in_Racc", "M_in_hsml", "M_in_Racc", "rho_hsml", "rho_Racc", "T_hsml",
          "M_star_in_Racc", "SFR_in_Racc", "Mdot_net_Racc", "Mdot_in_Racc", "Mdot_out_Racc", "N_shell_Racc"]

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
# Gas and stars around the BH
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

def read_rows(dset, idx):
    """dset[idx] for sorted indices idx, reading only the rows from the first to the last of them
    (the cells near the BH sit close together in the file)."""
    return dset[idx[0]:idx[-1] + 1][idx - idx[0]]

def concat(parts, shape):
    return np.concatenate(parts) if parts else np.empty(shape)

def extract_snapshot(basePath, snap, scale):
    """Gas mass and mean density inside R_acc and inside the kernel of the most massive BH, the
    mean gas temperature in the kernel, and the stellar mass, SFR and net gas inflow rate of
    R_acc. None if the snapshot has no BHs."""

    hd = header_of(basePath, snap)
    length, mass = units(hd)           # ckpc/h → physical kpc, 1e10 Msun/h → Msun
    vel = np.sqrt(hd['Time'])          # Snapshot velocities → peculiar km/s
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
    r_max = max(hsml, (1 + shell_half) * R_acc)

    # Gas cells within r_max and stars within R_acc of the BH, one file at a time
    gas = {key: [] for key in ('r', 'off', 'm', 'v', 'sfr', 'u', 'ne')}
    stars = {key: [] for key in ('m', 'v')}
    for i in range(hd['NumFilesPerSnapshot']):
        with h5py.File(il.snapshot.snapPath(basePath, snap, i), 'r') as f:
            npart = f['Header'].attrs['NumPart_ThisFile']

            if 'PartType0' in f and npart[0] > 0:
                g = f['PartType0']
                off = periodic_offset(g['Coordinates'][:] * length, bh_pos, BoxSize)
                r = np.linalg.norm(off, axis=1)
                idx = np.flatnonzero(r < r_max)
                if len(idx) > 0:
                    gas['r'].append(r[idx])
                    gas['off'].append(off[idx])
                    gas['m'].append(read_rows(g['Masses'], idx) * mass)
                    gas['v'].append(read_rows(g['Velocities'], idx) * vel)
                    gas['sfr'].append(read_rows(g['StarFormationRate'], idx))
                    gas['u'].append(read_rows(g['InternalEnergy'], idx))
                    gas['ne'].append(read_rows(g['ElectronAbundance'], idx))

            if 'PartType4' in f and npart[4] > 0:
                s = f['PartType4']
                r = np.linalg.norm(periodic_offset(s['Coordinates'][:] * length, bh_pos, BoxSize), axis=1)
                idx = np.flatnonzero(r < R_acc)
                # Wind particles are kept in PartType4 with a formation time <= 0
                if len(idx) > 0 and 'GFM_StellarFormationTime' in s:
                    idx = idx[read_rows(s['GFM_StellarFormationTime'], idx) > 0]
                if len(idx) > 0:
                    stars['m'].append(read_rows(s['Masses'], idx) * mass)
                    stars['v'].append(read_rows(s['Velocities'], idx) * vel)

    r, off = concat(gas['r'], (0,)), concat(gas['off'], (0, 3))
    m, v, sfr = concat(gas['m'], (0,)), concat(gas['v'], (0, 3)), concat(gas['sfr'], (0,))
    u_gas, ne = concat(gas['u'], (0,)), concat(gas['ne'], (0,))
    m_star, v_star = concat(stars['m'], (0,)), concat(stars['v'], (0, 3))

    in_hsml = r < hsml
    in_Racc = r < R_acc
    M_in_hsml = np.sum(m[in_hsml])
    M_in_Racc = np.sum(m[in_Racc])
    M_star = np.sum(m_star)

    # Temperature of the kernel's cells, as in load_gas_T_rho.py: InternalEnergy is in (km/s)^2,
    # ×1e10 for (cm/s)^2
    mu = 4 / (1 + 3*XH + 4*XH*ne[in_hsml]) * m_p
    T = (gamma - 1) * u_gas[in_hsml] * 1e10 * mu / k_B

    # Velocity frame: mass-weighted mean velocity of the gas and stars inside R_acc
    M_baryons = M_in_Racc + M_star
    if M_baryons > 0:
        v0 = (np.sum(m[in_Racc][:, None] * v[in_Racc], axis=0) + np.sum(m_star[:, None] * v_star, axis=0)) / M_baryons
    else:
        v0 = np.zeros(3)

    # Radial mass flux of the gas in the shell around R_acc [Msun/yr], > 0 outward
    shell = np.abs(r - R_acc) < shell_half * R_acc
    v_r = np.sum((v[shell] - v0) * off[shell], axis=1) / r[shell]
    flux = m[shell] * v_r / (2 * shell_half * R_acc) * kms_per_kpc_to_per_yr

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
        'T_hsml':           np.mean(T) if len(T) > 0 else np.nan, # K
        'M_star_in_Racc':   M_star,
        'SFR_in_Racc':      np.sum(sfr[in_Racc]),                 # Msun/yr
        'Mdot_net_Racc':    -np.sum(flux),                        # > 0 for net inflow
        'Mdot_in_Racc':     -np.sum(flux[flux < 0]),
        'Mdot_out_Racc':    np.sum(flux[flux > 0]),
        'N_shell_Racc':     np.count_nonzero(shell),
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
        if rec['N_shell_Racc'] == 0:
            print(f"{name}: No gas cells in the flux shell around R_acc at z = {z}, net flux = 0", flush = True)

    return arg, label, model, rundir, data

# -------------------------------------------------------
# Reading the saved files (used by plot_rho_Racc_kernel.py and plot_Racc_gas_budget.py)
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

    parser = argparse.ArgumentParser(description="Read the gas and stars inside the ff/modff accretion radius and inside "
                                                 "the BH kernel for plot_rho_Racc_kernel.py and plot_Racc_gas_budget.py.")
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
            hf.attrs['shell_half'] = shell_half
            hf.create_dataset("Redshifts", data=redshifts)
            for label in group_labels:
                label_group = hf.create_group(label)
                for model in subnames:
                    rundir, data = results[arg][label][model]
                    grp = label_group.create_group(model)
                    grp.attrs['run'] = rundir
                    for fld, values in data.items():
                        grp.create_dataset(fld, data=values)

    print("### Done, plot with plot_rho_Racc_kernel.py and plot_Racc_gas_budget.py", flush = True)
