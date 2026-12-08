"""
Read a BH and its surroundings in one run at one redshift, for plot_BH_environment.py, which
images where the BH sits among the dark matter, gas and stars, and which FoF group and SUBFIND
subhalo they belong to: e.g. to find out why the BH's host subhalo has no stars. Set up first for
the lenient ff run of the Constrained IC at z = 10
(Constrained/lenient/FF_constrained_AGN_stellar_lenient_correctd, the run
extract_lenient_data.py uses), whose BH's host subhalo has HostStellarMass = 0.

The BH is the most massive one in the snapshot, as in load_data_updated.py and
extract_lenient_data.py, or the one with --bh-id. Its host FoF group and subhalo are found from
its place in the snapshot, as in host_group() and host_subhalo() of load_data_updated.py: the
snapshot is stored by FoF group, then by subhalo within the group (in catalog order, from
GroupFirstSub), then the group's unbound fuzz, with the particles in no group last. Every gas
cell, DM particle, star and BH in the region is placed the same way and tagged:
    0  the BH's host subhalo
    1  another subhalo of the host FoF group
    2  the host FoF group's fuzz (in the group, in no subhalo)
    3  another FoF group
    4  no FoF group
As a check of that ordering, the particles the host subhalo's catalog lengths point to are
summed and compared with its SubhaloMassType (and SubhaloBHMass).

The region is a cube of half-width --half-width [physical kpc] around the centre (--center: the
BH, its host subhalo or its host FoF group). The default half-width is --width-r200 x R_200 of the
host FoF group, widened to hold the BH and its host subhalo's and group's centres. Saved:
    gas       position, mass, SFR, temperature, metallicity, FoF group, subhalo, tag
    dm        position, mass, FoF group, subhalo, tag
    stars     position, mass, wind flag (GFM_StellarFormationTime <= 0), FoF group, subhalo, tag
    bhs       every BH in the region: position, mass, ID, BH_Hsml, tag, which is the chosen BH
    subhalos  those centred in the region and every subhalo of the host FoF group
    groups    the FoF groups centred in the region and the host group
    diag      the numbers about the BH, its host group and subhalo, the stars nearest it and the
              gas in its kernel; summary() turns them into the text printed to the log and
              shown next to the image
Positions are relative to the centre in physical kpc, masses in Msun, SFRs in Msun/yr. The BH's
seeding redshift is looked up by its ID in the run's blackhole_seeding/*.txt (third column).

Saves output/BH_environment/{run}_z{z}.hdf5, {run} being the run directory relative to the root
it was found in with "/" → "_" (e.g. Constrained_lenient_FF_constrained_AGN_stellar_lenient_correctd),
with _BH{id} added when --bh-id is given. An existing file is kept unless --overwrite is given,
so rerun with --overwrite after changing --half-width or --center.

Usage (on a compute node; see submit_BH_environment.sh, which then runs plot_BH_environment.py):
    python load_BH_environment.py --run Constrained/lenient/FF_constrained_AGN_stellar_lenient_correctd --z 10
    python load_BH_environment.py --run Constrained/Repositioning_NoSF/FF_AGN_stellar_strict_Repo_NoSF \
        --z 8 --center subhalo --half-width 5 --overwrite
"""
import argparse
import os

import h5py
import numpy as np

import illustris_python.illustris_python as il
from load_data_updated import Filepath, outputpath
from load_BH_position_stochasticity import STANDARD, header_of, units, periodic_offset
from load_gas_T_rho import snapshot_redshifts, XH, gamma, k_B, m_p
from load_rho_Racc_kernel import bh_has_field, read_rows
from load_compare_sims import z_tag

# -------------------------------------------------------
# Settings (the run, redshift and region come from the command line)
# -------------------------------------------------------

ROOTS = [STANDARD, Filepath] # A relative --run is looked for in these, in this order
z_tol = 0.5                  # Largest |z_snapshot - z| for the snapshot used
fallback_half_width = 10.0   # Region half-width [physical kpc] when the BH has no host FoF group
Z_sun = 0.0127               # Solar metallicity (mass fraction), for the printed metallicities

RepoDir = os.path.dirname(os.path.abspath(__file__))
datadir = os.path.join(RepoDir, "output", "BH_environment")

# Particle types read in the region, their names in the saved file, and the fields read for each
region_types = {0: "gas", 1: "dm", 4: "stars"}
region_fields = {0: ['Masses', 'StarFormationRate', 'InternalEnergy', 'ElectronAbundance', 'GFM_Metallicity'],
                 1: ['Masses'],
                 4: ['Masses', 'GFM_StellarFormationTime']}

group_fields = ['GroupLenType', 'GroupPos', 'GroupMassType', 'GroupFirstSub', 'GroupNsubs', 'GroupBHMass',
                'Group_M_Crit200', 'Group_R_Crit200']
sub_fields = ['SubhaloLenType', 'SubhaloMassType', 'SubhaloPos', 'SubhaloBHMass']
optional_group_fields = ['GroupSFR']                       # NaN when the catalog lacks them
optional_sub_fields = ['SubhaloHalfmassRad', 'SubhaloSFR']
# A subhalo's FoF group is SubhaloGrNr in older Arepo catalogs, SubhaloGroupNr in newer ones (e.g.
# the lenient runs); whichever the catalog has is kept as SubhaloGrNr
grnr_fields = ['SubhaloGrNr', 'SubhaloGroupNr']

# Structure a particle belongs to, by tag
TAGS = ["the host subhalo", "another subhalo of the host FoF group", "the host FoF group's fuzz",
        "another FoF group", "no FoF group"]

# -------------------------------------------------------
# Run directories and data files
# -------------------------------------------------------

def resolve_run(arg):
    """Run directory of a command line argument (absolute, or relative to one of ROOTS, tried in
    order), and its label for file names: its path relative to that root with "/" → "_"."""
    if os.path.isabs(arg):
        candidates = [os.path.normpath(arg)]
    else:
        candidates = [os.path.normpath(os.path.join(root, arg)) for root in ROOTS]
    for rundir in candidates:
        if os.path.isdir(os.path.join(rundir, outputpath)):
            for root in ROOTS:
                if rundir.startswith(root + os.sep):
                    return rundir, os.path.relpath(rundir, root).replace(os.sep, '_')
            return rundir, os.path.basename(rundir)
    raise SystemExit(f"No {outputpath} directory in any of {candidates}!")

def data_file(label, z, bh_id=None):
    """output/BH_environment/{run}_z{z}[_BH{id}].hdf5"""
    tag = f"_BH{bh_id}" if bh_id is not None else ""
    return os.path.join(datadir, f"{label}_z{z_tag(z)}{tag}.hdf5")

def parse_args(description):
    """Command line shared with plot_BH_environment.py."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run", required=True,
                        help="Run directory (holding output/), absolute or relative to "
                             + " or ".join(ROOTS) + " (e.g. Constrained/lenient/FF_constrained_AGN_stellar_lenient_correctd)")
    parser.add_argument("--z", required=True, type=float, help=f"Redshift (the nearest snapshot, within {z_tol})")
    parser.add_argument("--bh-id", type=int, help="ParticleIDs of the BH to show (default: the most massive BH)")
    return parser

# -------------------------------------------------------
# Group catalog and BHs
# -------------------------------------------------------

def catalog_fields(basePath, snap, gName, fields, optional):
    """fields, plus those of optional that this group catalog has."""
    nfiles = il.groupcat.loadHeader(basePath, snap)['NumFiles']
    for i in range(nfiles):
        with h5py.File(il.groupcat.gcPath(basePath, snap, i), 'r') as f:
            if gName in f and len(f[gName].keys()) > 0:
                return fields + [x for x in optional if x in f[gName]]
    return fields

def load_catalogs(basePath, snap):
    """FoF groups and subhalos of the snapshot, None where there are none."""
    groups = il.groupcat.loadHalos(basePath, snap,
                                   fields=catalog_fields(basePath, snap, 'Group', group_fields, optional_group_fields))
    if groups['count'] == 0:
        print(f"No FoF groups in snapshot {snap}!", flush = True)
        return None, None
    subs = il.groupcat.loadSubhalos(basePath, snap,
                                    fields=catalog_fields(basePath, snap, 'Subhalo', sub_fields,
                                                          optional_sub_fields + grnr_fields))
    if subs['count'] == 0:
        print(f"No subhalos in snapshot {snap}!", flush = True)
        return groups, None

    # Each subhalo's FoF group, as SubhaloGrNr whatever the catalog calls it
    if 'SubhaloGrNr' not in subs:
        if 'SubhaloGroupNr' in subs:
            subs['SubhaloGrNr'] = subs.pop('SubhaloGroupNr')
        else: # Neither: the subhalos are stored group by group, GroupNsubs of them each
            print("No SubhaloGrNr or SubhaloGroupNr in the catalog, taking each subhalo's group from GroupNsubs", flush = True)
            nsubs = groups['GroupNsubs'].astype(np.int64)
            if nsubs.sum() != subs['count']:
                raise SystemExit(f"The groups have {nsubs.sum()} subhalos in all, but the catalog has {subs['count']}!")
            subs['SubhaloGrNr'] = np.repeat(np.arange(groups['count']), nsubs)
    return groups, subs

def opt(cat, key):
    """cat[key], or NaN for every entry if the catalog lacks that field."""
    return cat[key] if key in cat else np.full(cat['count'], np.nan)

def load_bhs(basePath, snap):
    """Every BH of the snapshot, None if there are none."""
    fields = ['Coordinates', 'BH_Mass', 'BH_Hsml', 'ParticleIDs', 'BH_Mdot']
    fields += [x for x in ('SinkKernelRadius', 'BH_Progs') if bh_has_field(basePath, snap, x)]
    bh = il.snapshot.loadSubset(basePath, snap, 5, fields=fields)
    return bh if bh['count'] > 0 else None

def pick_bh(bh, bh_id):
    """Index of the BH with ParticleIDs bh_id, or of the most massive BH if bh_id is None."""
    if bh_id is None:
        return int(np.argmax(bh['BH_Mass']))
    match = np.flatnonzero(bh['ParticleIDs'] == bh_id)
    if len(match) == 0:
        raise SystemExit(f"No BH with ID {bh_id} in this snapshot!")
    return int(match[0])

def seeding_redshift(basePath, bh_id):
    """Redshift the BH with this ID was seeded at, from blackhole_seeding/*.txt (columns: task,
    scale factor, BH ID, ...); NaN if it isn't there."""
    folder = os.path.join(basePath, 'blackhole_seeding')
    if not os.path.isdir(folder):
        return np.nan
    target = str(int(bh_id))
    for name in sorted(os.listdir(folder)):
        try:
            with open(os.path.join(folder, name)) as f:
                for line in f:
                    parts = line.split()
                    if len(parts) > 2 and parts[2] == target:
                        return 1.0 / float(parts[1]) - 1.0
        except (OSError, ValueError):
            continue
    return np.nan

# -------------------------------------------------------
# Which FoF group and subhalo a particle is in
# -------------------------------------------------------

def subhalo_starts(ptype, groups, subs):
    """Index of the first particle of type ptype of each subhalo among all particles of that type
    in the snapshot, and how many it has. A group's particles start with its first subhalo's
    (GroupFirstSub), then the next subhalo's, and so on."""
    group_len = groups['GroupLenType'][:, ptype].astype(np.int64) # Unsigned in the catalog
    group_start = np.cumsum(group_len) - group_len
    length = subs['SubhaloLenType'][:, ptype].astype(np.int64)
    before = np.cumsum(length) - length # Particles in all earlier subhalos
    grnr = subs['SubhaloGrNr'].astype(np.int64)
    first = groups['GroupFirstSub'][grnr].astype(np.int64)
    return group_start[grnr] + before - before[first], length

def particle_owners(index, ptype, groups, subs):
    """FoF group and subhalo (-1 for none) of the particles of type ptype at these indices among
    all particles of that type in the snapshot."""
    index = np.asarray(index, dtype=np.int64)
    grp = np.full(len(index), -1, dtype=np.int64)
    sub = np.full(len(index), -1, dtype=np.int64)
    if groups is None or len(index) == 0:
        return grp, sub

    group_ends = np.cumsum(groups['GroupLenType'][:, ptype].astype(np.int64))
    grouped = index < group_ends[-1]
    grp[grouped] = np.searchsorted(group_ends, index[grouped], side='right')
    if subs is None:
        return grp, sub

    # The last subhalo starting at or before each particle holds it, if it reaches that far
    start, length = subhalo_starts(ptype, groups, subs)
    j = np.searchsorted(start, index, side='right') - 1
    jj = np.clip(j, 0, None)
    inside = (j >= 0) & (index < start[jj] + length[jj]) & (subs['SubhaloGrNr'][jj].astype(np.int64) == grp)
    sub[inside] = j[inside]
    return grp, sub

def owner_tags(grp, sub, g, s):
    """Tag (see TAGS) of particles in FoF groups grp and subhalos sub, for a BH in group g and
    subhalo s (-1 for none)."""
    tag = np.where(grp >= 0, 3, 4).astype(np.int8)
    if g >= 0:
        in_g = grp == g
        tag[in_g] = 2
        tag[in_g & (sub >= 0)] = 1
        if s >= 0:
            tag[sub == s] = 0
    return tag

# -------------------------------------------------------
# Particles in the region and in the host subhalo
# -------------------------------------------------------

def read_field(p, key, idx, mass_table=0.0):
    """p[key][idx]: Masses from the mass table when the file has none, NaN for a missing field."""
    if key in p:
        return read_rows(p[key], idx)
    if key == 'Masses' and mass_table > 0:
        return np.full(len(idx), mass_table)
    return np.full(len(idx), np.nan)

def read_region(basePath, snap, hd, center, hw, host_ranges):
    """The particles of region_types within the cube of half-width hw [physical kpc] around center
    [code units]: their index among all particles of their type, position relative to center
    [physical kpc] and region_fields. Also the region_fields of the host subhalo's own particles,
    host_ranges[ptype] = (first, end) indices, wherever they are. One file at a time."""

    length = units(hd)[0]
    mass_table = hd.get('MassTable', np.zeros(6))
    region = {t: {key: [] for key in ['index', 'rel'] + region_fields[t]} for t in region_types}
    host = {t: {key: [] for key in region_fields[t]} for t in region_types}
    offset = np.zeros(6, dtype=np.int64) # Particles of each type in the earlier files

    nfiles = hd['NumFilesPerSnapshot']
    for i in range(nfiles):
        with h5py.File(il.snapshot.snapPath(basePath, snap, i), 'r') as f:
            npart = f['Header'].attrs['NumPart_ThisFile'].astype(np.int64)
            for t in region_types:
                if npart[t] == 0 or f"PartType{t}" not in f:
                    continue
                p = f[f"PartType{t}"]

                rel = periodic_offset(p['Coordinates'][:], center, hd['BoxSize']) * length
                idx = np.flatnonzero(np.all(np.abs(rel) < hw, axis=1))
                if len(idx) > 0:
                    region[t]['index'].append(offset[t] + idx)
                    region[t]['rel'].append(rel[idx])
                    for key in region_fields[t]:
                        region[t][key].append(read_field(p, key, idx, mass_table[t]))
                del rel

                lo = max(host_ranges[t][0] - offset[t], 0)
                hi = min(host_ranges[t][1] - offset[t], npart[t])
                if hi > lo:
                    idx = np.arange(lo, hi)
                    for key in region_fields[t]:
                        host[t][key].append(read_field(p, key, idx, mass_table[t]))
        offset += npart
        print(f"  Read file {i + 1}/{nfiles}", flush = True)

    def join(parts, shape):
        return np.concatenate(parts) if parts else np.empty(shape)

    for t in region_types:
        region[t] = {key: join(v, (0, 3) if key == 'rel' else (0,)) for key, v in region[t].items()}
        region[t]['index'] = region[t]['index'].astype(np.int64)
        host[t] = {key: join(v, (0,)) for key, v in host[t].items()}
    return region, host

def temperature(u, ne):
    """Gas temperature [K] from InternalEnergy [(km/s)^2] and ElectronAbundance, as in load_gas_T_rho.py."""
    mu = 4 / (1 + 3*XH + 4*XH*ne) * m_p
    return (gamma - 1) * u * 1e10 * mu / k_B

def mass_weighted(x, m):
    return np.sum(m * x) / np.sum(m) if np.sum(m) > 0 else np.nan

# -------------------------------------------------------
# Text summary (printed here, shown next to the image by plot_BH_environment.py)
# -------------------------------------------------------

def _e(x):
    return f"{x:.2e}" if np.isfinite(x) else "N/A"

def _g(x):
    return f"{x:.3g}" if np.isfinite(x) else "N/A"

def summary(d):
    """Lines of text about the BH, its host and the stars and gas around it, from the diag dict."""
    L = [f"{d['run']}", f"snapshot {d['snap']}, z = {d['z']:.2f}", ""]
    if not (d['order_ok'] and (d['s'] < 0 or d['host_match'])):
        L += ["WARNING: the snapshot may not be in group order,", "the structure tags are unreliable!", ""]

    L += [f"BH {d['bh_id']}",
          f"  M_BH = {_e(d['bh_mass'])} Msun, Mdot = {_e(d['bh_mdot'])} Msun/yr",
          f"  seeded at z = {_g(d['bh_seed_z'])}, BH_Progs = {d['bh_progs']}",
          f"  h_BH = {_g(d['bh_hsml'])} kpc, R_acc = {_g(d['bh_rsink'])} kpc",
          f"  BHs: {d['n_bh_box']} in the box, {d['n_bh_group']} in the host FoF,",
          f"       {d['n_bh_sub']} in the host subhalo", ""]

    if d['g'] < 0:
        L += ["Host FoF group: none, the BH is in no FoF group", ""]
    else:
        m = d['grp_mass_type']
        L += [f"Host FoF group {d['g']}: {d['grp_nsubs']} subhalos, {d['grp_nsubs_stars']} with stars",
              f"  M_200 = {_e(d['grp_M200'])} Msun, R_200 = {_g(d['grp_R200'])} kpc",
              f"  M_DM = {_e(m[1])}, M_gas = {_e(m[0])} Msun",
              f"  M_* = {_e(m[4])} Msun, SFR = {_e(d['grp_sfr'])} Msun/yr",
              f"  BH is {_g(d['grp_dist_bh'])} kpc ({_g(d['grp_dist_bh'] / d['grp_R200'])} R_200) from its centre", ""]

    if d['s'] < 0:
        L += ["Host subhalo: none, the BH is in its group's fuzz" if d['g'] >= 0 else "Host subhalo: none", ""]
    else:
        n, m = d['sub_len_type'], d['sub_mass_type']
        kind = "central" if d['sub_central'] else f"satellite, rank {d['sub_rank']}"
        L += [f"Host subhalo {d['s']} ({kind} in its group)",
              f"  N_gas = {n[0]}, N_DM = {n[1]}, N_* = {n[4]}, N_BH = {n[5]}",
              f"  M_DM = {_e(m[1])}, M_gas = {_e(m[0])} Msun",
              f"  M_* = {_e(m[4])} Msun (stars {_e(d['host_star_mass'])}, wind {_e(d['host_wind_mass'])})",
              f"  SFR = {_e(d['sub_sfr'])} Msun/yr, {d['host_gas_nsf']} star-forming gas cells",
              f"  gas <T>_m = {_e(d['host_gas_T'])} K, <Z>_m = {_g(d['host_gas_Z'] / Z_sun)} Z_sun",
              f"  half-mass radius {_g(d['sub_halfmass'])} kpc, BH {_g(d['sub_dist_bh'])} kpc from its centre",
              "  its particles' masses match the catalog" if d['host_match']
              else "  WARNING: its particles' masses DON'T match the catalog", ""]

    if d['top_star_sub'] >= 0:
        L += [f"Most stars in the host FoF: subhalo {d['top_star_sub']} ({'central' if d['top_star_central'] else 'satellite'})",
              f"  M_* = {_e(d['top_star_mass'])} Msun, {_g(d['top_star_dist'])} kpc from the BH", ""]
    elif d['g'] >= 0:
        L += ["No subhalo of the host FoF group has stars", ""]

    if np.isfinite(d['near_star_dist']):
        where = TAGS[d['near_star_tag']] + (f" (subhalo {d['near_star_sub']})" if d['near_star_sub'] >= 0 else "")
        L += [f"Nearest star particle: {_g(d['near_star_dist'])} kpc from the BH,", f"  in {where}"]
    else:
        L += ["No star particles in the region"]
    by = d['region_star_mass_by_tag']
    L += [f"  stars within h_BH: {d['n_star_hsml']}, within 1 kpc: {d['n_star_1kpc']}",
          f"  M_* in the region [Msun]: host subhalo {_e(by[0])},",
          f"    other subhalos {_e(by[1])}, fuzz {_e(by[2])},",
          f"    other FoF {_e(by[3])}, no FoF {_e(by[4])}",
          f"  wind particles in the region: {d['n_wind_region']}", ""]

    L += [f"Gas within h_BH: {d['kern_n']} cells, {_e(d['kern_mass'])} Msun",
          f"  <T>_m = {_e(d['kern_T'])} K, <Z>_m = {_g(d['kern_Z'] / Z_sun)} Z_sun",
          f"  SFR = {_e(d['kern_sfr'])} Msun/yr"]
    return L

# -------------------------------------------------------
# Saving and reading (reading is used by plot_BH_environment.py)
# -------------------------------------------------------

def save(fname, attrs, parts, diag):
    with h5py.File(fname, 'w') as f:
        for key, val in attrs.items():
            f.attrs[key] = val
        for name, arrays in parts.items():
            grp = f.create_group(name)
            for key, val in arrays.items():
                grp.create_dataset(key, data=val)
        dg = f.create_group('diag')
        for key, val in diag.items():
            dg.attrs[key] = val

def read(fname):
    """{'attrs': ..., 'diag': ..., and one dict of arrays per saved part (gas, dm, stars, bhs,
    subhalos, groups)}"""
    with h5py.File(fname, 'r') as f:
        out = {"attrs": dict(f.attrs.items()), "diag": dict(f['diag'].attrs.items())}
        for name in f:
            if name != 'diag':
                out[name] = {key: f[name][key][:] for key in f[name]}
    return out

# -------------------------------------------------------
# Run
# -------------------------------------------------------

def main():

    parser = parse_args("Read a BH and its surroundings at one redshift, for plot_BH_environment.py.")
    parser.add_argument("--half-width", type=float,
                        help="Half-width of the region [physical kpc] (default: --width-r200 x R_200 of the "
                             "host FoF group, widened to hold the BH and its host subhalo's and group's centres)")
    parser.add_argument("--width-r200", type=float, default=1.5,
                        help="Default half-width of the region in units of the host group's R_200 (default: %(default)s)")
    parser.add_argument("--center", choices=["BH", "subhalo", "group"], default="BH",
                        help="Centre the region on the BH, its host subhalo or its host FoF group (default: %(default)s)")
    parser.add_argument("--overwrite", action="store_true", help="Read the run again even if the data file exists")
    args = parser.parse_args()

    rundir, label = resolve_run(args.run)
    basePath = os.path.join(rundir, outputpath)
    fname = data_file(label, args.z, args.bh_id)
    if os.path.isfile(fname) and not args.overwrite:
        print(f"### {fname} exists, not reading the run again (--overwrite to redo)", flush = True)
        return

    # ---- Snapshot ----
    snapz = snapshot_redshifts(basePath)
    if not snapz:
        raise SystemExit(f"No complete snapshots in {basePath}!")
    snap = min(snapz, key=lambda n: abs(snapz[n] - args.z))
    if abs(snapz[snap] - args.z) > z_tol:
        raise SystemExit(f"No snapshot within {z_tol} of z = {args.z} in {basePath} "
                         f"(nearest: snapshot {snap} at z = {snapz[snap]:.2f})!")
    print(f"### {rundir}: snapshot {snap} at z = {snapz[snap]:.3f}", flush = True)

    hd = header_of(basePath, snap)
    length, mass = units(hd) # ckpc/h → physical kpc, 1e10 Msun/h → Msun
    BoxSize = hd['BoxSize']  # Code units

    # ---- The BH and its host ----
    bh = load_bhs(basePath, snap)
    if bh is None:
        raise SystemExit(f"No BHs in snapshot {snap}!")
    k = pick_bh(bh, args.bh_id)

    groups, subs = load_catalogs(basePath, snap)
    bh_grp, bh_sub = particle_owners(np.arange(bh['count']), 5, groups, subs)
    g, s = int(bh_grp[k]), int(bh_sub[k])
    print(f"### BH {bh['ParticleIDs'][k]} (index {k} of {bh['count']}): FoF group {g}, subhalo {s}", flush = True)

    # The host's BH mass includes this BH, unless the snapshot isn't in group order
    order_ok = True
    if g >= 0 and groups['GroupBHMass'][g] < bh['BH_Mass'][k] * (1 - 1e-4):
        order_ok = False
    if s >= 0 and subs['SubhaloBHMass'][s] < bh['BH_Mass'][k] * (1 - 1e-4):
        order_ok = False
    if not order_ok:
        print("WARNING: the host has less BH mass than the BH, the snapshot may not be in group order!", flush = True)

    # ---- Region ----
    bh_pos = bh['Coordinates'][k].astype(np.float64)
    sub_pos = subs['SubhaloPos'][s].astype(np.float64) if s >= 0 else None
    grp_pos = groups['GroupPos'][g].astype(np.float64) if g >= 0 else None

    center_on = args.center
    center = {"BH": bh_pos, "subhalo": sub_pos, "group": grp_pos}[center_on]
    if center is None:
        print(f"The BH has no host {center_on}, centring on the BH instead!", flush = True)
        center_on, center = "BH", bh_pos

    def rel(pos):
        """Position(s) [code units] relative to the centre [physical kpc]"""
        return periodic_offset(np.asarray(pos, dtype=np.float64), center, BoxSize) * length

    R200 = groups['Group_R_Crit200'][g] * length if g >= 0 and groups['Group_R_Crit200'][g] > 0 else np.nan

    if args.half_width is not None:
        hw = args.half_width
    else:
        hw = args.width_r200 * R200 if np.isfinite(R200) else fallback_half_width
        for pos in (bh_pos, sub_pos, grp_pos):
            if pos is not None:
                hw = max(hw, 1.2 * np.max(np.abs(rel(pos))))
    hw = min(hw, 0.5 * BoxSize * length)
    print(f"### Region: half-width {hw:.3g} kpc around the {center_on} (host R_200 = {R200:.3g} kpc)", flush = True)

    # Host subhalo's particles, by their indices among all particles of their type
    host_ranges = {t: (0, 0) for t in region_types}
    if s >= 0:
        for t in region_types:
            start, count = subhalo_starts(t, groups, subs)
            host_ranges[t] = (start[s], start[s] + count[s])

    region, host = read_region(basePath, snap, hd, center, hw, host_ranges)

    # ---- Particles in the region, tagged by the structure they belong to ----
    parts = {}
    for t, name in region_types.items():
        r = region[t]
        grp, sub = particle_owners(r['index'], t, groups, subs)
        out = {"rel": r['rel'], "mass": r['Masses'] * mass, "grp": grp, "sub": sub, "tag": owner_tags(grp, sub, g, s)}
        if t == 0:
            out.update(sfr=r['StarFormationRate'], T=temperature(r['InternalEnergy'], r['ElectronAbundance']),
                       Z=r['GFM_Metallicity'])
        if t == 4:
            out['wind'] = r['GFM_StellarFormationTime'] <= 0 # Wind particles are kept in PartType4
        parts[name] = out
        print(f"{name}: {len(out['mass'])} in the region", flush = True)

    bh_rel = rel(bh['Coordinates'])
    in_cube = np.all(np.abs(bh_rel) < hw, axis=1)
    parts["bhs"] = {"rel": bh_rel[in_cube], "mass": bh['BH_Mass'][in_cube] * mass, "id": bh['ParticleIDs'][in_cube],
                    "hsml": bh['BH_Hsml'][in_cube] * length, "tag": owner_tags(bh_grp, bh_sub, g, s)[in_cube],
                    "target": np.arange(bh['count'])[in_cube] == k}
    if not in_cube[k]:
        print("WARNING: the BH is outside the region, increase --half-width or centre on the BH!", flush = True)

    if subs is not None:
        sub_rel = rel(subs['SubhaloPos'])
        idx = np.flatnonzero(np.all(np.abs(sub_rel) < hw, axis=1) | (subs['SubhaloGrNr'] == g))
        parts["subhalos"] = {"index": idx, "rel": sub_rel[idx], "mass_type": subs['SubhaloMassType'][idx] * mass,
                             "len_type": subs['SubhaloLenType'][idx].astype(np.int64),
                             "grnr": subs['SubhaloGrNr'][idx].astype(np.int64),
                             "halfmass": opt(subs, 'SubhaloHalfmassRad')[idx] * length, "sfr": opt(subs, 'SubhaloSFR')[idx]}
    else:
        parts["subhalos"] = {"index": np.empty(0, dtype=np.int64), "rel": np.empty((0, 3)), "mass_type": np.empty((0, 6)),
                             "len_type": np.empty((0, 6), dtype=np.int64), "grnr": np.empty(0, dtype=np.int64),
                             "halfmass": np.empty(0), "sfr": np.empty(0)}

    if groups is not None:
        grp_rel_all = rel(groups['GroupPos'])
        idx = np.flatnonzero(np.all(np.abs(grp_rel_all) < hw, axis=1) | (np.arange(groups['count']) == g))
        parts["groups"] = {"index": idx, "rel": grp_rel_all[idx], "M200": groups['Group_M_Crit200'][idx] * mass,
                           "R200": groups['Group_R_Crit200'][idx] * length, "mass_type": groups['GroupMassType'][idx] * mass}
    else:
        parts["groups"] = {"index": np.empty(0, dtype=np.int64), "rel": np.empty((0, 3)), "M200": np.empty(0),
                           "R200": np.empty(0), "mass_type": np.empty((0, 6))}

    # ---- Numbers ----
    nan3, nan4, nan6 = np.full(3, np.nan), np.full(4, np.nan), np.full(6, np.nan)
    b = bh_rel[k]
    d = dict(run=label, snap=snap, z=hd['Redshift'], hw=hw, center_on=center_on, order_ok=order_ok,
             bh_id=int(bh['ParticleIDs'][k]), bh_rel=b, bh_mass=bh['BH_Mass'][k] * mass,
             bh_hsml=bh['BH_Hsml'][k] * length,
             bh_rsink=bh['SinkKernelRadius'][k] * length if 'SinkKernelRadius' in bh else np.nan,
             bh_mdot=bh['BH_Mdot'][k] * 1e10 / 0.978 / 1e9, # Msun/yr
             bh_progs=int(bh['BH_Progs'][k]) if 'BH_Progs' in bh else -1,
             bh_seed_z=seeding_redshift(basePath, bh['ParticleIDs'][k]),
             n_bh_box=int(bh['count']), n_bh_group=int(np.sum(bh_grp == g)) if g >= 0 else 0,
             n_bh_sub=int(np.sum(bh_sub == s)) if s >= 0 else 0, g=g, s=s)

    # Host FoF group, and its subhalo with the most stars
    d.update(grp_rel=nan3, grp_M200=np.nan, grp_R200=np.nan, grp_mass_type=nan6, grp_sfr=np.nan, grp_nsubs=0,
             grp_nsubs_stars=0, grp_dist_bh=np.nan, top_star_sub=-1, top_star_mass=np.nan, top_star_central=False,
             top_star_dist=np.nan)
    if g >= 0:
        first, nsubs = int(groups['GroupFirstSub'][g]), int(groups['GroupNsubs'][g])
        c = rel(grp_pos)
        d.update(grp_rel=c, grp_M200=groups['Group_M_Crit200'][g] * mass, grp_R200=R200,
                 grp_mass_type=groups['GroupMassType'][g] * mass, grp_sfr=opt(groups, 'GroupSFR')[g],
                 grp_nsubs=nsubs, grp_dist_bh=np.linalg.norm(b - c))
        if nsubs > 0 and subs is not None:
            mstar = subs['SubhaloMassType'][first:first + nsubs, 4] * mass
            d['grp_nsubs_stars'] = int(np.sum(mstar > 0))
            if mstar.max() > 0:
                j = first + int(np.argmax(mstar))
                d.update(top_star_sub=j, top_star_mass=mstar.max(), top_star_central=(j == first),
                         top_star_dist=np.linalg.norm(b - rel(subs['SubhaloPos'][j])))

    # Host subhalo, from the catalog and from its own particles
    d.update(sub_rel=nan3, sub_central=False, sub_rank=-1, sub_len_type=np.full(6, -1), sub_mass_type=nan6,
             sub_sfr=np.nan, sub_halfmass=np.nan, sub_dist_bh=np.nan, host_part_mass=nan4, host_cat_mass=nan4,
             host_match=False, host_gas_nsf=0, host_gas_T=np.nan, host_gas_Z=np.nan, host_star_mass=np.nan,
             host_wind_mass=np.nan)
    if s >= 0:
        first = int(groups['GroupFirstSub'][g])
        c = rel(sub_pos)
        d.update(sub_rel=c, sub_central=(s == first), sub_rank=s - first,
                 sub_len_type=subs['SubhaloLenType'][s].astype(np.int64), sub_mass_type=subs['SubhaloMassType'][s] * mass,
                 sub_sfr=opt(subs, 'SubhaloSFR')[s], sub_halfmass=opt(subs, 'SubhaloHalfmassRad')[s] * length,
                 sub_dist_bh=np.linalg.norm(b - c))

        m_gas, m_dm, m_4 = host[0]['Masses'] * mass, host[1]['Masses'] * mass, host[4]['Masses'] * mass
        wind = host[4]['GFM_StellarFormationTime'] <= 0
        # Gas, DM and PartType4 (stars + wind) masses against SubhaloMassType, BH_Mass against SubhaloBHMass
        part = np.array([m_gas.sum(), m_dm.sum(), m_4.sum(), np.sum(bh['BH_Mass'][bh_sub == s]) * mass])
        cat = np.array([*(subs['SubhaloMassType'][s, [0, 1, 4]] * mass), subs['SubhaloBHMass'][s] * mass])
        d.update(host_part_mass=part, host_cat_mass=cat, host_match=bool(np.allclose(part, cat, rtol=1e-3, atol=1.0)),
                 host_gas_nsf=int(np.sum(host[0]['StarFormationRate'] > 0)),
                 host_gas_T=mass_weighted(temperature(host[0]['InternalEnergy'], host[0]['ElectronAbundance']), m_gas),
                 host_gas_Z=mass_weighted(host[0]['GFM_Metallicity'], m_gas),
                 host_star_mass=m_4[~wind].sum(), host_wind_mass=m_4[wind].sum())
        if not d['host_match']:
            print(f"WARNING: the host subhalo's particles (gas, DM, PartType4, BH) add up to {part} Msun, "
                  f"its catalog says {cat} Msun: the snapshot may not be in group order!", flush = True)

    # Stars near the BH
    st = parts["stars"]
    star = ~st['wind']
    dist = np.linalg.norm(st['rel'][star] - b, axis=1)
    d.update(near_star_dist=np.nan, near_star_tag=-1, near_star_sub=-1)
    if len(dist) > 0:
        j = int(np.argmin(dist))
        d.update(near_star_dist=dist[j], near_star_tag=int(st['tag'][star][j]), near_star_sub=int(st['sub'][star][j]))
    d.update(n_star_hsml=int(np.sum(dist < d['bh_hsml'])), n_star_1kpc=int(np.sum(dist < 1.0)),
             region_star_mass_by_tag=np.array([st['mass'][star & (st['tag'] == t)].sum() for t in range(len(TAGS))]),
             n_wind_region=int(np.sum(st['wind'])))

    # Gas in the BH's kernel
    gas = parts["gas"]
    kern = np.linalg.norm(gas['rel'] - b, axis=1) < d['bh_hsml']
    d.update(kern_n=int(np.sum(kern)), kern_mass=gas['mass'][kern].sum(), kern_sfr=gas['sfr'][kern].sum(),
             kern_T=mass_weighted(gas['T'][kern], gas['mass'][kern]), kern_Z=mass_weighted(gas['Z'][kern], gas['mass'][kern]))
    if np.any(np.abs(b) + d['bh_hsml'] > hw):
        print("WARNING: the BH's kernel reaches outside the region, its gas numbers miss some cells!", flush = True)

    # ---- Log ----
    print("\n" + "\n".join(summary(d)) + "\n", flush = True)

    sb = parts["subhalos"]
    in_g = np.flatnonzero(sb['grnr'] == g) if g >= 0 else np.empty(0, dtype=int)
    if len(in_g) > 0:
        print(f"### Subhalos of the host FoF group {g} (up to 30)", flush = True)
        print(f"{'sub':>8} {'N_gas':>7} {'N_DM':>7} {'N_*':>6} {'N_BH':>5} {'M_DM [Msun]':>12} {'M_* [Msun]':>11} "
              f"{'SFR [Msun/yr]':>13} {'d_BH [kpc]':>10}", flush = True)
        for i in in_g[:30]:
            n, m = sb['len_type'][i], sb['mass_type'][i]
            mark = "  <- host" if sb['index'][i] == s else ""
            print(f"{sb['index'][i]:>8} {n[0]:>7} {n[1]:>7} {n[4]:>6} {n[5]:>5} {m[1]:>12.3e} {m[4]:>11.3e} "
                  f"{sb['sfr'][i]:>13.3e} {np.linalg.norm(sb['rel'][i] - b):>10.3g}{mark}", flush = True)

    # ---- Save ----
    attrs = dict(run=label, rundir=rundir, snap=snap, z=hd['Redshift'], requested_z=args.z, half_width=hw,
                 center_on=center_on, BoxSize=BoxSize * length)
    os.makedirs(datadir, exist_ok=True)
    save(fname, attrs, parts, d)
    print(f"### Saved {fname}", flush = True)


if __name__ == "__main__":
    main()
