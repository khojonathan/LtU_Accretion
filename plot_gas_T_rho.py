"""
Make the 2x3 figure of the gas density and temperature around the most massive BH against
redshift for the three ICs (columns: Large / Medium / Small halos), as in cells 15-18 of
LtU_Accretion_Paper_Figs.ipynb (Plots/Big_T_rho_rotated_samey.png), for the runs
{Bondi,FF,modFF}_{AGN,noAGN}_{stellar,lowstellar}_* in one base directory per IC, e.g. the
_Repo_NoSF runs in {Constrained,Zooms,Small_Uniform}/Repositioning_NoSF.

Top row:    log BH_Density, the gas density the most massive BH sees [Msun / physical kpc^3].
Bottom row: log of the mean temperature of the gas cells inside that BH's kernel (BH_Hsml) [K].
Each line is the mean (of the logs) over the six runs sharing one setting: AGN / No AGN (red,
thick: 3 accretion models x 2 stellar settings) and Stellar / Low Stellar (blue: 3 accretion
models x 2 AGN settings). A point is left out wherever any of its six runs lacks that redshift,
so every point is an average over the same runs.

Step 1 reads the snapshots and writes, for each IC's base directory,
output/Temps/{basedir}_gas_BH_properties.hdf5 ("/" in basedir replaced by "_"), in the same
layout as Gas_Temps.py, so load_temps.py reads it too. Step 2 makes the figure from those
files; --plot-only skips step 1.

The quantities are those of Gas_Temps.py, except that:
  - a redshift is filled only by a snapshot within z_tol of it (Gas_Temps.py took the nearest
    snapshot whatever its redshift, so a run that hadn't reached z = 6 got its z = 7 data twice)
  - distances to the BH wrap around the periodic box
  - lengths use the snapshot's own scale factor and HubbleParam
The gas is read one snapshot file at a time, keeping only the cells near the BH, so memory
stays low even for the 512^3 Small_Uniform box.

Usage (on a compute node; see submit_gas_T_rho.sh):
    python plot_gas_T_rho.py                      # Repositioning_NoSF runs of the three ICs
    python plot_gas_T_rho.py --large Constrained/Repositioning --medium Zooms/Repositioning \
        --small Small_Uniform/Repositioning
    python plot_gas_T_rho.py --plot-only          # remake the figure from output/Temps/
"""
import argparse
import os
from glob import glob
from multiprocessing import Pool

import h5py
import numpy as np

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from astropy import constants as cons

import illustris_python.illustris_python as il
from load_data_updated import Filepath, outputpath
from plot_BH_position_stochasticity import header_of, periodic_offset

# -------------------------------------------------------
# Settings
# -------------------------------------------------------

redshifts = np.arange(6, 17) # As in Gas_Temps.py
z_tol = 0.5                  # Largest |z_snapshot - z| for a snapshot to stand in for redshift z

# One column per IC. d = radius [physical kpc] of the sphere around the BH used for rho_in_d,
# as in Gas_Temps.py (rho_in_d is stored but not plotted, as in the paper figure)
ics = {
    "large":  dict(title='Large Halo IC',  d=0.375, default="Constrained/Repositioning_NoSF"),
    "medium": dict(title='Medium Halo IC', d=0.140, default="Zooms/Repositioning_NoSF"),
    "small":  dict(title='Small Halo IC',  d=0.140, default="Small_Uniform/Repositioning_NoSF"),
}

# Lines: runs whose name has `value` as its `part`-th "_"-separated piece
# ({model}_{AGN|noAGN}_{stellar|lowstellar}_...)
groups = {
    'AGN':         dict(part=1, value='AGN',        color='red',  ls='-',  lw=3),
    'No AGN':      dict(part=1, value='noAGN',      color='red',  ls='--', lw=3),
    'Stellar':     dict(part=2, value='stellar',    color='blue', ls='-',  lw=1.5),
    'Low Stellar': dict(part=2, value='lowstellar', color='blue', ls='--', lw=1.5),
}
models = ("Bondi", "FF", "modFF")

# y-axis limits of the paper figure; None to fit the data
rho_lim = (6.7, 12.5)
T_lim = (4.2, 6.1)

XH = 0.76
gamma = 5 / 3
k_B = cons.k_B.cgs.value
m_p = cons.m_p.cgs.value

RepoDir = os.path.dirname(os.path.abspath(__file__))
datadir = os.path.join(RepoDir, "output", "Temps")

gas_fields = ['Masses', 'StarFormationRate', 'InternalEnergy', 'ElectronAbundance']
bh_fields = ['BH_Mass', 'BH_U', 'BH_Density', 'BH_Hsml', 'Coordinates', 'BH_HostHaloMass']

# What step 1 stores for each run and redshift (same names as Gas_Temps.py)
stored_datasets = ['gas_masses', 'gas_coords', 'gas_sfr_in_hsml', 'gas_temps', 'bh_coords']
stored_attrs = ['hsml', 'bh_mass', 'bh_rho', 'bh_U', 'rho_in_d', 'bh_halo_mass', 'z_snapshot']

# -------------------------------------------------------
# Step 1: gas and BH properties from the snapshots
# -------------------------------------------------------

def runs_in(basedir):
    """Run directories in basedir named {model}_{AGN|noAGN}_{stellar|lowstellar}_*."""
    runs = []
    for d in sorted(glob(os.path.join(basedir, "*"))):
        parts = os.path.basename(d).split("_")
        if (os.path.isdir(d) and len(parts) >= 3 and parts[0] in models
                and parts[1] in ("AGN", "noAGN") and parts[2] in ("stellar", "lowstellar")):
            runs.append(d)
    if len(runs) != 12:
        print(f"Warning: expected 12 runs in {basedir}, found {len(runs)}", flush = True)
    return runs

def snapshot_redshifts(basePath):
    """{snapshot number: redshift} of the snapshots in basePath with all their files written."""
    out = {}
    if not os.path.isdir(basePath):
        return out
    for name in os.listdir(basePath):
        num = name[len("snapdir_"):]
        if not (name.startswith("snapdir_") and num.isdigit()):
            continue
        n = int(num)
        try:
            with h5py.File(il.snapshot.snapPath(basePath, n), 'r') as f:
                z, nfiles = f['Header'].attrs['Redshift'], f['Header'].attrs['NumFilesPerSnapshot']
        except (OSError, KeyError):
            continue
        if all(os.path.isfile(il.snapshot.snapPath(basePath, n, i)) for i in range(nfiles)):
            out[n] = z
    return out

def extract_snapshot(basePath, snap, d):
    """Most massive BH's properties and the gas in its kernel, as in Gas_Temps.py.
    None if the snapshot has no BHs."""

    hd = header_of(basePath, snap)
    length = hd['Time'] / hd['HubbleParam'] # ckpc/h → physical kpc
    mass = 1e10 / hd['HubbleParam']         # 1e10 Msun/h → Msun
    BoxSize = hd['BoxSize'] * length

    bh = il.snapshot.loadSubset(basePath, snap, 5, fields=bh_fields)
    if bh['count'] == 0:
        return None

    k = np.argmax(bh['BH_Mass'])
    bh_pos = bh['Coordinates'][k] * length
    hsml = bh['BH_Hsml'][k] * length
    r_max = max(hsml, d)

    # Gas within r_max of the BH, one file at a time, plus the nearest cell anywhere
    # (rho_in_d falls back on it when no cell is within d, as in Gas_Temps.py)
    near_r, near_off, near = [], [], {fld: [] for fld in gas_fields}
    nearest_r, nearest_mass = np.inf, np.nan

    for i in range(hd['NumFilesPerSnapshot']):
        with h5py.File(il.snapshot.snapPath(basePath, snap, i), 'r') as f:
            if 'PartType0' not in f or f['Header'].attrs['NumPart_ThisFile'][0] == 0:
                continue
            g = f['PartType0']
            off = periodic_offset(g['Coordinates'][:] * length, bh_pos, BoxSize)
            r = np.sqrt(np.sum(off**2, axis=1))

            j = np.argmin(r)
            if r[j] < nearest_r:
                nearest_r, nearest_mass = r[j], g['Masses'][j] * mass

            idx = np.flatnonzero(r < r_max)
            if len(idx) == 0:
                continue
            near_r.append(r[idx])
            near_off.append(off[idx])
            for fld in gas_fields:
                near[fld].append(g[fld][:][idx])

    if near_r:
        r = np.concatenate(near_r)
        off = np.concatenate(near_off)
        gas = {fld: np.concatenate(near[fld]) for fld in gas_fields}
    else:
        r, off = np.empty(0), np.empty((0, 3))
        gas = {fld: np.empty(0) for fld in gas_fields}

    gas_mass = gas['Masses'] * mass
    in_hsml = r < hsml
    in_d = r < d

    # Temperature: InternalEnergy is in (km/s)^2, ×1e10 for (cm/s)^2
    mu = 4 / (1 + 3*XH + 4*XH*gas['ElectronAbundance'][in_hsml]) * m_p
    T = (gamma - 1) * gas['InternalEnergy'][in_hsml] * 1e10 * mu / k_B

    M_in_d = np.sum(gas_mass[in_d]) if np.any(in_d) else nearest_mass

    return {
        'gas_masses':      gas_mass[in_hsml],
        'gas_coords':      bh_pos + off[in_hsml], # Physical kpc, unwrapped around the BH
        'gas_sfr_in_hsml': gas['StarFormationRate'][in_hsml],
        'gas_temps':       T,
        'bh_coords':       bh_pos,
        'hsml':            hsml,
        'bh_mass':         bh['BH_Mass'][k] * mass,
        'bh_rho':          bh['BH_Density'][k] * mass / length**3, # Msun / physical kpc^3
        'bh_U':            bh['BH_U'][k],
        'rho_in_d':        M_in_d / (4/3 * np.pi * d**3),          # Msun / physical kpc^3
        'bh_halo_mass':    bh['BH_HostHaloMass'][k] * mass,
        'z_snapshot':      hd['Redshift'],
    }

def extract_run(task):
    """{redshift: record from extract_snapshot, or None} for one run."""

    col, rundir, d = task
    name = os.path.basename(rundir)
    basePath = os.path.join(rundir, outputpath)
    print(f"  Loading: {rundir}", flush = True)

    snapz = snapshot_redshifts(basePath)
    records = {}

    for z in redshifts:
        snap = min(snapz, key=lambda n: abs(snapz[n] - z)) if snapz else None
        if snap is None or abs(snapz[snap] - z) > z_tol:
            print(f"{name}: No snapshot at z = {z}, leaving it empty!", flush = True)
            records[z] = None
            continue
        records[z] = extract_snapshot(basePath, snap, d)
        if records[z] is None:
            print(f"{name}: No BHs at z = {z}, leaving it empty!", flush = True)

    return col, name, records

def write_box(h5name, results):
    """Same layout as Gas_Temps.py: /{run}/z_{z}/ with the gas datasets and BH attributes,
    and attrs['empty'] = True where there's no data."""
    with h5py.File(h5name, 'w') as fbox:
        fbox.attrs['redshifts'] = redshifts
        for name in sorted(results):
            sim_grp = fbox.create_group(name)
            for z, rec in results[name].items():
                zgrp = sim_grp.create_group(f'z_{z}')
                if rec is None:
                    zgrp.attrs['empty'] = True
                    continue
                for key in stored_datasets:
                    zgrp.create_dataset(key, data=rec[key])
                for key in stored_attrs:
                    zgrp.attrs[key] = rec[key]

# -------------------------------------------------------
# Step 2: the figure
# -------------------------------------------------------

def read_box(h5name):
    """Run names, and log BH_Density and log mean kernel gas temperature as [run, redshift]
    arrays (NaN where there's no data)."""
    with h5py.File(h5name, 'r') as f:
        names = list(f.keys())
        rho = np.full((len(names), len(redshifts)), np.nan)
        T = np.full((len(names), len(redshifts)), np.nan)
        for i, name in enumerate(names):
            for j, z in enumerate(redshifts):
                key = f'z_{z}'
                if key not in f[name] or f[name][key].attrs.get('empty', False):
                    continue
                zgrp = f[name][key]
                rho[i, j] = np.log10(zgrp.attrs['bh_rho'])
                temps = zgrp['gas_temps'][...]
                if len(temps) > 0:
                    T[i, j] = np.log10(np.mean(temps))
    return names, rho, T

def group_means(names, values, label):
    """Mean over the runs of each group, NaN wherever any of its runs is missing."""
    means = {}
    for gname, g in groups.items():
        members = [i for i, n in enumerate(names) if n.split("_")[g['part']] == g['value']]
        if not members:
            continue
        means[gname] = np.mean(values[members], axis=0)
        gaps = redshifts[np.isnan(means[gname])]
        if len(gaps) > 0:
            print(f"  {label}, {gname}: no point at z = {list(gaps)} (a run is missing it)", flush = True)
    return means

def plot_figure(data, outname):

    fig, axs = plt.subplots(2, 3, sharex=True, figsize=(14, 7))

    for c, col in enumerate(ics):
        if data.get(col) is None or not np.isfinite(data[col][1]).any():
            for ax in axs[:, c]:
                ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, ha='center', va='center', fontsize=20, color='gray')
            continue

        names, rho, T = data[col]
        for r, (values, label) in enumerate([(rho, 'rho'), (T, 'T')]):
            for gname, mean in group_means(names, values, f"{ics[col]['title']} {label}").items():
                g = groups[gname]
                axs[r, c].plot(redshifts, mean, color=g['color'], ls=g['ls'], lw=g['lw'])

            finite = values[np.isfinite(values)]
            if len(finite) > 0:
                print(f"  {ics[col]['title']} log {label}: runs span {finite.min():.2f} to {finite.max():.2f}", flush = True)

    for c, col in enumerate(ics):
        axs[0, c].set_title(ics[col]['title'], fontsize=30)

    axs[0, 0].set_ylabel(r'$\log \rho\,[\rm M_\odot\,kpc^{-3}]$', fontsize=25)
    axs[1, 0].set_ylabel(r'$\log T\,[\rm K]$', fontsize=25)

    for r, lim in enumerate([rho_lim, T_lim]):
        for ax in axs[r]:
            if lim is not None:
                ax.set_ylim(*lim)
            ax.grid(alpha=0.5)
            if ax is not axs[r][0]:
                ax.tick_params(labelleft=False)
            if r == 1:
                ax.set_xlabel('Redshift', fontsize=25)
        if lim is None: # Share the fitted limits across the row
            lo = min(ax.get_ylim()[0] for ax in axs[r])
            hi = max(ax.get_ylim()[1] for ax in axs[r])
            for ax in axs[r]:
                ax.set_ylim(lo, hi)

    # Legend from proxies, so it's there even if the Small column has no data
    handles = [Line2D([], [], color=g['color'], ls=g['ls'], lw=g['lw'], label=gname) for gname, g in groups.items()]
    axs[0, 2].legend(handles=handles, fontsize=18)

    fig.tight_layout()
    fig.subplots_adjust(hspace=0, wspace=0)
    fig.savefig(outname)
    plt.close(fig)

# -------------------------------------------------------
# Command line
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Make the 2x3 gas density + temperature vs redshift figure for the three ICs.")
    for col, ic in ics.items():
        parser.add_argument(f"--{col}", default=ic['default'],
                            help=f"Base directory of the {ic['title']} runs, absolute or relative to Filepath (default: %(default)s)")
    parser.add_argument("--plot-only", action="store_true",
                        help="Skip reading the snapshots and plot from the files already in output/Temps/")
    parser.add_argument("--outdir", default=os.path.join(RepoDir, "Plots", "Referee_plots", "Repos"),
                        help="Directory to save the figure in (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(datadir, exist_ok=True)

    basedirs, h5names = {}, {}
    for col in ics:
        basedir = os.path.normpath(os.path.join(Filepath, getattr(args, col))) # Unchanged if already absolute
        name = os.path.relpath(basedir, Filepath) if basedir.startswith(Filepath + os.sep) else os.path.basename(basedir)
        basedirs[col] = basedir
        h5names[col] = os.path.join(datadir, f"{name.replace(os.sep, '_')}_gas_BH_properties.hdf5")

    if not args.plot_only:

        tasks = []
        for col in ics:
            if not os.path.isdir(basedirs[col]):
                print(f"Warning: no such directory {basedirs[col]}, the {ics[col]['title']} column will be empty", flush = True)
                continue
            tasks += [(col, rundir, ics[col]['d']) for rundir in runs_in(basedirs[col])]

        # Size the pool from the Slurm allocation, not the whole node
        nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", len(os.sched_getaffinity(0))))
        print(f"### Reading {len(tasks)} runs with {nproc} processes", flush = True)

        results = {col: {} for col in ics}
        with Pool(processes=max(1, min(nproc, len(tasks)))) as pool:
            for col, name, records in pool.imap_unordered(extract_run, tasks):
                results[col][name] = records

        for col in ics:
            if results[col]:
                print(f"### Writing {h5names[col]}", flush = True)
                write_box(h5names[col], results[col])

    data = {}
    for col in ics:
        if os.path.isfile(h5names[col]):
            print(f"### {ics[col]['title']}: {h5names[col]}", flush = True)
            data[col] = read_box(h5names[col])
        else:
            print(f"Warning: no {h5names[col]}, the {ics[col]['title']} column will be empty", flush = True)

    tag = os.path.basename(basedirs['large']) # e.g. Repositioning_NoSF
    outname = os.path.join(args.outdir, f"Big_T_rho_{tag}.png")
    plot_figure(data, outname)
    print(f"Saved {outname}", flush = True)
