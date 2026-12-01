"""
Show how much the BH positions change between runs that differ only in Arepo's random seed.

Input is a family of runs with identical setups except for RANDOM_REALIZATION in the Config,
e.g. the dynamical friction (BH_DF_DISCRETE) runs in Constrained/old:
    FF_constrained_noAGN_fewseeds_stellar_correctd{,_random,_random2}  (RANDOM_REALIZATION unset/1234/1235)
    Bondi_constrained_AGN_stellar_SM5_LW300{,_random,_random2}         (RANDOM_REALIZATION unset/1234/12345)
The first run is the reference. All runs share the ICs, so they form the same halos; only where
and when the BHs are seeded, and how they move afterwards, change.

Figure
------
Top row, one panel per redshift: projected dark matter surface density around the target halo
(from the reference run), with every BH in the region drawn on top: colour and marker = run,
large marker = that run's most massive BH. Each run's BHs are placed relative to its own
centre of the target halo, so halo-to-halo shifts between runs don't show up as BH scatter.
The dashed circle is R_200 of the target halo. The numbers in each panel are the rms spread of
the runs' most massive BHs around their mean position (sigma_pos), and the mean over the runs of
those BHs' kernel radius <h_BH>, the sphere holding their DesNumNgbBlackHole nearest gas cells
(BH_Hsml by default, see --kernel-field).

Bottom left: distance of each run's most massive BH from the centre (potential minimum) of the
FoF group it sits in, with the DM gravitational softening as the resolution floor. A BH that is
itself the group's potential minimum (offset 0) is drawn at offset_floor.
Bottom right: mass of each run's most massive BH, to show what the position scatter does to
the growth.

The target halo is the FoF group holding the reference run's most massive BH at the last
snapshot all runs share. At earlier snapshots it is found again from its DM particle IDs (the
group holding most of them), and in the other runs as the most massive group near that centre.

Saves Plots/Referee_plots/BH_stochasticity/{family}_BH_positions.png, where {family} is the
common start of the run names, and a cache of everything plotted in output/ so the figure can
be remade with --replot without reading the snapshots again.

Usage (on a compute node; see submit_BH_position_stochasticity.sh):
    python plot_BH_position_stochasticity.py --basedir Constrained/old \
        --runs FF_constrained_noAGN_fewseeds_stellar_correctd{,_random,_random2}
    python plot_BH_position_stochasticity.py ... --zmaps 14 12 10 9   # choose the map redshifts
    python plot_BH_position_stochasticity.py ... --replot             # remake from the cache
"""
import argparse
import os
import pickle

import h5py
import numpy as np

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

import illustris_python.illustris_python as il

# -------------------------------------------------------
# Settings (the runs and redshifts come from the command line)
# -------------------------------------------------------

STANDARD = "/standard/torrey-group/jkho/LtU_Accretion" # Relative --basedir is taken relative to this
outputpath = "output"

proj = (0, 1)        # Axes in the plane of the image (0 = x, 1 = y, 2 = z)
nbins = 200          # Histogram bins per side of each map
fallback_half_width = 5.0 # Map half-width [physical kpc] when the target halo has no R_200
offset_floor = 1e-3  # Offsets of exactly 0 (BH = the group's potential minimum) are drawn here [kpc]

# Categorical colours in fixed order (one per run) and a marker per run, so runs can be told
# apart without colour
COLORS  = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

RepoDir = os.path.dirname(os.path.abspath(__file__))
plotdir = os.path.join(RepoDir, "Plots", "Referee_plots", "BH_stochasticity")
cachedir = os.path.join(RepoDir, "output")

# -------------------------------------------------------
# Reading
# -------------------------------------------------------

def periodic_offset(pos, center, BoxSize):
    d = pos - center
    return d - BoxSize * np.round(d / BoxSize)

def snapshots_of(basePath):
    """Snapshot numbers that have both a snapshot and a group catalog."""
    snaps = []
    for name in os.listdir(basePath):
        if name.startswith("snapdir_"):
            n = int(name.split("_")[1])
            if os.path.isfile(il.snapshot.snapPath(basePath, n)) and os.path.isfile(il.groupcat.gcPath(basePath, n)):
                snaps.append(n)
    return sorted(snaps)

def read_params(rundir):
    """The run's used parameters as strings (empty if the file is missing)."""
    fn = os.path.join(rundir, "param_used_LtU.txt-usedvalues")
    p = {}
    if os.path.isfile(fn):
        with open(fn) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    p[parts[0]] = parts[1]
    return p

def header_of(basePath, snap):
    """Snapshot Header, plus HubbleParam and BoxSize, which newer Arepo versions keep in the
    Parameters group instead (or, failing that, in the run's used-parameter file)."""
    with h5py.File(il.snapshot.snapPath(basePath, snap), 'r') as f:
        hd = dict(f['Header'].attrs.items())
        if 'Parameters' in f:
            for key in ['HubbleParam', 'BoxSize']:
                if key not in hd and key in f['Parameters'].attrs:
                    hd[key] = f['Parameters'].attrs[key]
    missing = [key for key in ['HubbleParam', 'BoxSize'] if key not in hd]
    if missing:
        p = read_params(os.path.dirname(os.path.normpath(basePath)))
        for key in missing:
            if key not in p:
                raise SystemExit(f"No {key} in the snapshot header, its Parameters, or the used-parameter file of {basePath}!")
            hd[key] = float(p[key])
    return hd

def units(hd):
    """Conversions from snapshot units: ckpc/h → physical kpc, 1e10 Msun/h → Msun."""
    h = hd['HubbleParam']
    return hd['Time'] / h, 1e10 / h

def load_groups(basePath, snap):
    g = il.groupcat.loadHalos(basePath, snap, fields=['GroupLenType', 'GroupPos', 'GroupMass', 'Group_R_Crit200'])
    return g if g['count'] > 0 else None

def load_bhs(basePath, snap, kernel_field=None):
    """BH positions and masses, plus the kernel radius field if given (NaN if the run lacks it)."""
    bh = il.snapshot.loadSubset(basePath, snap, 5, fields=['Coordinates', 'BH_Mass'])
    if bh['count'] == 0:
        return None
    if kernel_field is not None:
        try:
            bh['kernel'] = il.snapshot.loadSubset(basePath, snap, 5, fields=[kernel_field])
        except Exception as e:
            print(f"No {kernel_field} in {basePath} snapshot {snap} ({e}), kernel radius unknown!", flush = True)
            bh['kernel'] = np.full(bh['count'], np.nan)
    return bh

def group_of(index, LenType_column):
    """FoF group of particles from their index in the snapshot (particles are stored in group
    order, ungrouped ones last); -1 if not in a group."""
    ends = np.cumsum(LenType_column)
    g = np.searchsorted(ends, index, side='right')
    return np.where(np.asarray(index) < ends[-1], g, -1)

def dm_softening(rundir):
    """Physical DM softening [kpc/h] as a function of a, from the run's parameters (None if missing)."""
    p = read_params(rundir)
    try:
        return float(p['SofteningComovingType1']), float(p['SofteningMaxPhysType1'])
    except KeyError:
        return None

# -------------------------------------------------------
# Most massive BH of every run at every shared snapshot
# -------------------------------------------------------

def load_track(basePath, name, snaps):

    print(f"### Most massive BH vs z: {name}", flush = True)

    t = {k: np.full(len(snaps), np.nan) for k in ["z", "M_BH", "offset"]}
    t["N_BH"] = np.zeros(len(snaps), dtype=int)

    for i, snap in enumerate(snaps):
        hd = header_of(basePath, snap)
        length, mass = units(hd)
        t["z"][i] = hd['Redshift']

        bh = load_bhs(basePath, snap)
        if bh is None:
            continue

        k = np.argmax(bh['BH_Mass'])
        t["N_BH"][i] = bh['count']
        t["M_BH"][i] = bh['BH_Mass'][k] * mass

        groups = load_groups(basePath, snap)
        if groups is None:
            continue
        g = group_of(k, groups['GroupLenType'][:, 5])
        if g >= 0:
            t["offset"][i] = np.linalg.norm(periodic_offset(bh['Coordinates'][k], groups['GroupPos'][g], hd['BoxSize'])) * length
        else:
            print(f"{name}: Most massive BH is in no FoF group at z = {hd['Redshift']:.2f}, no offset!", flush = True)

    return t

# -------------------------------------------------------
# Target halo and the maps
# -------------------------------------------------------

def target_dm_ids(refPath, snap):
    """DM IDs of the target halo: the FoF group holding the reference run's most massive BH."""

    groups = load_groups(refPath, snap)
    if groups is None:
        raise SystemExit(f"No FoF groups in the reference run at snapshot {snap}!")

    bh = load_bhs(refPath, snap)
    g = group_of(np.argmax(bh['BH_Mass']), groups['GroupLenType'][:, 5]) if bh is not None else -1
    if g < 0:
        g = int(np.argmax(groups['GroupMass']))
        print(f"Reference run: most massive BH is in no group at snapshot {snap}, using the most massive group ({g})!", flush = True)

    ids = il.snapshot.loadSubset(refPath, snap, 1, fields=['ParticleIDs'])
    lens = groups['GroupLenType'][:, 1]
    start = np.sum(lens[:g])
    print(f"### Target halo: group {g} at snapshot {snap}, {lens[g]} DM particles", flush = True)
    return np.sort(ids[start:start + lens[g]])

def make_map(refPath, runs, snap, target_ids, width_r200, half_width_fixed, kernel_field):

    hd = header_of(refPath, snap)
    z = hd['Redshift']
    length, mass = units(hd)
    BoxSize = hd['BoxSize']
    print(f"### Map at z = {z:.2f} (snapshot {snap})", flush = True)

    # ---- Target halo in the reference run, from its DM IDs ----
    dm = il.snapshot.loadSubset(refPath, snap, 1, fields=['ParticleIDs', 'Coordinates'], float32=True)
    tracked = np.isin(dm['ParticleIDs'], target_ids)
    groups = load_groups(refPath, snap)

    center, R200 = None, np.nan
    if groups is not None:
        ngrouped = np.sum(groups['GroupLenType'][:, 1])
        idx = np.flatnonzero(tracked[:ngrouped])
        if len(idx) > 0:
            g = np.argmax(np.bincount(group_of(idx, groups['GroupLenType'][:, 1])))
            center = groups['GroupPos'][g].astype(np.float64)
            if groups['Group_R_Crit200'][g] > 0:
                R200 = groups['Group_R_Crit200'][g] * length
            print(f"Target halo = group {g}, holding {np.mean(group_of(idx, groups['GroupLenType'][:, 1]) == g):.0%} "
                  f"of its grouped tracked DM; R_200 = {R200:.3g} kpc", flush = True)
    if center is None: # Not in a group yet: centre on the tracked particles
        p = dm['Coordinates'][tracked].astype(np.float64)
        center = (p[0] + np.median(periodic_offset(p, p[0], BoxSize), axis=0)) % BoxSize
        print(f"Target halo is in no group at z = {z:.2f}, centring on its DM particles!", flush = True)

    if half_width_fixed is not None:
        hw = half_width_fixed
    elif np.isfinite(R200):
        hw = width_r200 * R200
    else:
        hw = fallback_half_width

    # ---- DM surface density around it ----
    rel = periodic_offset(dm['Coordinates'], center, BoxSize) * length
    del dm
    in_cube = np.all(np.abs(rel) < hw, axis=1) # Also sets the depth of the projection
    rel = rel[in_cube]

    m_dm = hd['MassTable'][1] if 'MassTable' in hd else 0 # 0 → read the per-particle masses
    if m_dm > 0:
        weights = np.full(len(rel), m_dm * mass)
    else: # DM masses stored per particle
        weights = il.snapshot.loadSubset(refPath, snap, 1, fields=['Masses'])[in_cube] * mass

    xi, yi = proj
    edges = np.linspace(-hw, hw, nbins + 1)
    sigma = np.histogram2d(rel[:, xi], rel[:, yi], bins=(edges, edges), weights=weights)[0].T / (edges[1] - edges[0])**2
    del rel, weights

    out = {"snap": snap, "z": z, "hw": hw, "R200": R200, "edges": edges, "sigma": sigma, "runs": []}

    # ---- BHs of every run, relative to that run's own centre of the target halo ----
    match_radius = 0.5 * (R200 if np.isfinite(R200) else hw) / length # Code units

    for run in runs:
        r = {"rel": np.empty((0, 3)), "M": np.empty(0), "k": -1, "shift": np.nan}
        rc = center
        if run["path"] != refPath:
            g_run = load_groups(run["path"], snap)
            if g_run is not None:
                d = np.linalg.norm(periodic_offset(g_run['GroupPos'], center, BoxSize), axis=1)
                near = np.flatnonzero(d < match_radius)
                if len(near) > 0:
                    rc = g_run['GroupPos'][near[np.argmax(g_run['GroupMass'][near])]].astype(np.float64)
                else:
                    print(f"{run['name']}: No group near the target halo at z = {z:.2f}, using the reference centre!", flush = True)
        r["shift"] = np.linalg.norm(periodic_offset(rc, center, BoxSize)) * length

        bh = load_bhs(run["path"], snap, kernel_field)
        if bh is not None:
            rel_bh = periodic_offset(bh['Coordinates'], rc, BoxSize) * length
            M = bh['BH_Mass'] * mass
            k = np.argmax(M)
            inside = np.all(np.abs(rel_bh) < hw, axis=1)
            r["rel"], r["M"] = rel_bh[inside], M[inside]
            r["k"] = int(np.sum(inside[:k])) if inside[k] else -1 # Its index among the BHs in the map
            r["k_rel"] = rel_bh[k] # Most massive BH, even when outside the map
            r["k_kernel"] = bh['kernel'][k] * length # Its kernel radius [physical kpc]
            print(f"{run['name']}: {bh['count']} BHs, {inside.sum()} in the map; most massive "
                  f"{M[k]:.3e} Msun at {np.linalg.norm(rel_bh[k]):.3g} kpc from the halo centre"
                  f"{'' if inside[k] else ' (outside the map!)'}, {kernel_field} = {r['k_kernel']:.3g} kpc; "
                  f"halo centre {r['shift']:.3g} kpc from the reference's", flush = True)
        else:
            print(f"{run['name']}: No BHs at z = {z:.2f}", flush = True)
        out["runs"].append(r)

    # rms spread of the most massive BHs about their mean position
    P = np.array([r["k_rel"] for r in out["runs"] if "k_rel" in r])
    out["spread"] = np.sqrt(np.mean(np.sum((P - P.mean(axis=0))**2, axis=1))) if len(P) > 1 else np.nan
    out["n_with_bh"] = len(P)
    print(f"rms spread of the most massive BHs at z = {z:.2f}: {out['spread']:.3g} kpc ({len(P)} runs)", flush = True)

    # Mean kernel (neighbour sphere) radius of the most massive BHs, over the runs that have one
    K = np.array([r["k_kernel"] for r in out["runs"] if "k_kernel" in r])
    K = K[np.isfinite(K)]
    out["kernel"] = K.mean() if len(K) > 0 else np.nan
    print(f"Mean {kernel_field} of the most massive BHs at z = {z:.2f}: {out['kernel']:.3g} kpc ({len(K)} runs)", flush = True)

    return out

# -------------------------------------------------------
# Figure
# -------------------------------------------------------

def plot_figure(data, outname):

    runs, tracks, maps = data["runs"], data["tracks"], data["maps"]
    n = len(maps)
    xi, yi = proj

    fig = plt.figure(figsize=(4.3 * n + 1.5, 10))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 0.85], hspace=0.32)
    axs_map = outer[0].subgridspec(1, n, wspace=0.25).subplots(squeeze=False)[0]
    axs_bot = outer[1].subgridspec(1, 2, wspace=0.25).subplots()

    # Same grey scale in every map
    filled = np.concatenate([m["sigma"][m["sigma"] > 0] for m in maps])
    vmax = filled.max()
    norm = LogNorm(vmin=max(filled.min(), vmax * 1e-4), vmax=vmax)
    cmap = plt.get_cmap('Greys').copy()
    cmap.set_bad(cmap(0.0))

    # ======= Maps =======

    for ax, m in zip(axs_map, maps):
        im = ax.pcolormesh(m["edges"], m["edges"], np.ma.masked_equal(m["sigma"], 0), norm=norm, cmap=cmap, rasterized=True)

        if np.isfinite(m["R200"]):
            ax.add_patch(Circle((0, 0), m["R200"], fill=False, ls='--', lw=1.2, edgecolor='#555555'))
        ax.plot(0, 0, marker='+', ms=14, mew=1.5, color='k', zorder=2)

        for i, (run, r) in enumerate(zip(runs, m["runs"])):
            if len(r["M"]) == 0:
                continue
            others = np.arange(len(r["M"])) != r["k"]
            ax.scatter(r["rel"][others, xi], r["rel"][others, yi], s=28, marker=MARKERS[i], color=COLORS[i],
                       edgecolor='white', linewidth=0.6, alpha=0.85, zorder=3)
            if r["k"] >= 0:
                ax.scatter(r["rel"][r["k"], xi], r["rel"][r["k"], yi], s=130, marker=MARKERS[i], color=COLORS[i],
                           edgecolor='white', linewidth=1.5, zorder=4 + i)

        hw = m["hw"]
        ax.set_xlim(-hw, hw)
        ax.set_ylim(-hw, hw)
        ax.set_aspect('equal')
        ax.set_title(f"z = {m['z']:.0f}", size=20)
        ax.set_xlabel(rf'$\Delta {"xyz"[xi]}~[\rm kpc]$', size=18)

        spread = (rf"$\rm \sigma_{{pos}} = {m['spread']:.2g}~kpc$" if np.isfinite(m["spread"])
                  else r"$\rm \sigma_{pos}$ = N/A")
        kernel = m.get("kernel", np.nan) # Missing in caches made before it was added
        if np.isfinite(kernel):
            spread += "\n" + rf"$\rm \langle h_{{BH}} \rangle = {kernel:.2g}~kpc$"
        ax.text(0.04, 0.04, spread + f"\n{m['n_with_bh']}/{len(runs)} runs with BHs", transform=ax.transAxes,
                ha='left', va='bottom', fontsize=13, bbox=dict(facecolor='white', edgecolor='none', alpha=0.8))

    axs_map[0].set_ylabel(rf'$\Delta {"xyz"[yi]}~[\rm kpc]$', size=18) # Each map keeps its tick labels: the scales differ

    cbar = fig.colorbar(im, ax=list(axs_map), fraction=0.015, pad=0.01)
    cbar.set_label(r'$\rm \Sigma_{DM}~[M_\odot\,kpc^{-2}]$', size=16)

    key = [Line2D([], [], ls='', marker='o', ms=11, color='#444444', mec='white', label='Most massive BH'),
           Line2D([], [], ls='', marker='o', ms=5, color='#444444', mec='white', label='Other BHs'),
           Line2D([], [], ls='--', color='#555555', label=r'$\rm R_{200}$ of target halo'),
           Line2D([], [], ls='', marker='+', ms=12, mew=1.5, color='k', label='Halo centre')]
    axs_map[-1].legend(handles=key, fontsize=11, loc='upper right', framealpha=0.85)

    # ======= Offset from host centre and BH mass vs z =======

    ax_off, ax_m = axs_bot

    for i, (run, t) in enumerate(zip(runs, tracks)):
        style = dict(color=COLORS[i], marker=MARKERS[i], ms=6, lw=2, mec='white', mew=0.6)
        # A BH that is itself the group's potential minimum has offset 0, draw it at the floor
        ax_off.plot(t["z"], np.where(t["offset"] == 0, offset_floor, t["offset"]), **style)
        ax_m.plot(t["z"], t["M_BH"], **style)

    if data["softening"] is not None:
        zs = tracks[0]["z"]
        eps_c, eps_max = data["softening"]
        eps = np.minimum(eps_c / (1 + zs), eps_max) / data["h"]
        ax_off.plot(zs, eps, ls=':', lw=2, color='#777777', label='DM softening')
        ax_off.legend(fontsize=13, loc='lower left')

    for ax in axs_bot:
        for m in maps: # Tie the bottom panels to the map redshifts
            ax.axvline(m["z"], color='#bbbbbb', lw=1, zorder=0)
        ax.set_yscale('log')
        ax.grid(alpha=0.4)
        ax.set_xlabel('Redshift', size=18)

    ax_off.set_ylabel(r'$\rm r_{BH}$ from host centre [kpc]', size=18)
    ax_m.set_ylabel(r'$\rm M_{BH}~[M_\odot]$', size=18)
    ax_off.set_title('Most massive BH: offset', size=17)
    ax_m.set_title('Most massive BH: mass', size=17)

    handles = [Line2D([], [], color=COLORS[i], marker=MARKERS[i], ms=9, lw=2, mec='white', label=run["label"])
               for i, run in enumerate(runs)]
    fig.legend(handles=handles, loc='upper center', ncol=len(runs), fontsize=14, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(data["title"], size=18, y=1.045)

    fig.savefig(outname, bbox_inches='tight', dpi=200)
    plt.close(fig)

# -------------------------------------------------------
# Run
# -------------------------------------------------------

def default_labels(names):
    """Part of each run name after the common start ('default' for the run that is just the start)."""
    start = os.path.commonprefix(names)
    labels = [n[len(start):].strip("_") or "default" for n in names]
    return labels if len(set(labels)) == len(labels) else names

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Compare BH positions in runs that differ only in their random seed.")
    parser.add_argument("--basedir", required=True,
                        help=f"Directory holding the runs, absolute or relative to {STANDARD} (e.g. Constrained/Repositioning)")
    parser.add_argument("--runs", nargs="+", required=True, help="Run directories in basedir; the first is the reference")
    parser.add_argument("--labels", nargs="+", help="Legend label of each run (default: what differs in the names)")
    parser.add_argument("--zmaps", nargs="+", type=float,
                        help="Redshifts of the maps (nearest shared snapshot). Default: --nmaps evenly spaced "
                             "from the first snapshot where every run has a BH to the last shared one")
    parser.add_argument("--nmaps", type=int, default=4, help="Number of maps when --zmaps isn't given (default: %(default)s)")
    parser.add_argument("--width-r200", type=float, default=1.5, help="Map half-width in units of the target halo's R_200 (default: %(default)s)")
    parser.add_argument("--half-width", type=float, help="Fixed map half-width [physical kpc], overrides --width-r200")
    parser.add_argument("--kernel-field", default="BH_Hsml",
                        help="BH field giving its kernel radius, the sphere holding DesNumNgbBlackHole gas neighbours: "
                             "BH_Hsml (every run) or SinkKernelRadius (free-fall runs' accretion kernel) (default: %(default)s)")
    parser.add_argument("--replot", action="store_true", help="Remake the figure from the cache instead of reading the snapshots")
    args = parser.parse_args()

    if len(args.runs) > len(COLORS):
        raise SystemExit(f"At most {len(COLORS)} runs fit in one figure, got {len(args.runs)}!")
    labels = args.labels or default_labels(args.runs)
    if len(labels) != len(args.runs):
        raise SystemExit(f"Got {len(labels)} labels for {len(args.runs)} runs!")

    basedir = os.path.normpath(os.path.join(STANDARD, args.basedir)) # Unchanged if already absolute
    family = os.path.commonprefix(args.runs).strip("_") or args.runs[0]

    os.makedirs(plotdir, exist_ok=True)
    os.makedirs(cachedir, exist_ok=True)
    outname = os.path.join(plotdir, f"{family}_BH_positions.png")
    cachename = os.path.join(cachedir, f"BH_position_stochasticity_{family}.pkl")

    if args.replot:
        with open(cachename, 'rb') as f:
            data = pickle.load(f)
        if [r["name"] for r in data["runs"]] != args.runs:
            raise SystemExit(f"{cachename} holds the runs {[r['name'] for r in data['runs']]}, not {args.runs}!")
        for r, lab in zip(data["runs"], labels):
            r["label"] = lab
        print(f"### Replotting from {cachename}", flush = True)
        plot_figure(data, outname)
        print(f"### Saved {outname}", flush = True)
        raise SystemExit(0)

    runs = []
    for name, lab in zip(args.runs, labels):
        path = os.path.join(basedir, name, outputpath)
        if not os.path.isdir(path):
            raise SystemExit(f"No {outputpath} directory for {name} in {basedir}!")
        runs.append({"name": name, "label": lab, "path": path})
    refPath = runs[0]["path"]

    # Snapshots every run has, checked to be at the same redshift
    snaps = sorted(set.intersection(*[set(snapshots_of(r["path"])) for r in runs]))
    if not snaps:
        raise SystemExit("The runs share no snapshots!")
    for snap in snaps:
        zs = [header_of(r["path"], snap)['Redshift'] for r in runs]
        if np.ptp(zs) > 0.01:
            raise SystemExit(f"Snapshot {snap} is at different redshifts in the runs: {zs}")
    print(f"### {len(runs)} runs in {basedir}, sharing snapshots {snaps[0]}-{snaps[-1]}", flush = True)

    tracks = [load_track(r["path"], r["name"], snaps) for r in runs]
    zs = tracks[0]["z"]

    print("### Most massive BH: M_BH [Msun] / offset from host centre [kpc]", flush = True)
    for i, z in enumerate(zs):
        row = "  ".join(f"{t['M_BH'][i]:9.3e}/{t['offset'][i]:7.3g}" for t in tracks)
        print(f"z = {z:5.2f}: {row}", flush = True)

    # Map snapshots
    if args.zmaps:
        map_snaps = sorted({snaps[np.argmin(np.abs(zs - z))] for z in args.zmaps})
    else:
        have_bh = np.array([t["N_BH"] > 0 for t in tracks])
        first = np.flatnonzero(have_bh.all(axis=0))
        if len(first) == 0:
            first = np.flatnonzero(have_bh.any(axis=0))
            if len(first) == 0:
                raise SystemExit("No run has a BH in any shared snapshot!")
            print("No snapshot where every run has a BH, starting the maps at the first BH in any run!", flush = True)
        idx = np.unique(np.round(np.linspace(first[0], len(snaps) - 1, args.nmaps)).astype(int))
        map_snaps = [snaps[i] for i in idx]
    print(f"### Maps at snapshots {map_snaps}", flush = True)

    target_ids = target_dm_ids(refPath, snaps[-1])
    maps = [make_map(refPath, runs, s, target_ids, args.width_r200, args.half_width, args.kernel_field) for s in map_snaps]

    hd = header_of(refPath, snaps[-1])
    data = {
        "runs": runs, "tracks": tracks, "maps": maps,
        "softening": dm_softening(os.path.dirname(refPath)), "h": hd['HubbleParam'],
        "title": f"{os.path.relpath(basedir, STANDARD) if basedir.startswith(STANDARD + os.sep) else basedir}: "
                 f"{family}, {len(runs)} random seeds",
    }

    with open(cachename, 'wb') as f:
        pickle.dump(data, f)
    print(f"### Saved {cachename}", flush = True)

    plot_figure(data, outname)
    print(f"### Saved {outname}", flush = True)
