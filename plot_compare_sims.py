"""
Compare the gas around the most massive BH in two simulations at one redshift.

Each panel is a 2D histogram of the gas (projected gas surface density) with a point at
the BH's position and a circle marking its kernel (BH_Hsml). Under each panel are the BH
mass, the dark matter and stellar masses of the BH's host, and the average gas density
and temperature inside the BH's kernel.

Both simulations live in the same base directory ({basedir}/{sim}/output/), e.g.
Constrained/Repositioning or Small_Uniform/Repositioning_NoSF. A relative base directory is
taken relative to Filepath in load_data_updated.py. The BH and its host are picked the same
way as in load_data_updated.py: the most massive BH, and the subhalo containing it.

The base directory, simulations and redshift are set in submit_compare_sims.sh and passed on
the command line:
    python plot_compare_sims.py --basedir Constrained/Repositioning_NoSF \
        --sim1 FF_AGN_stellar_strict_Repo_NoSF --sim2 Bondi_AGN_stellar_strict_Repo_NoSF --z 9

Saves Plots/Referee_plots/Comparing_sims/{basedir}_{Sim1}_vs_{Sim2}_z{z}.png, with the "/"
in a relative basedir replaced by "_" (e.g. Constrained_Repositioning_NoSF_...)
"""
import argparse
import os
import numpy as np

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle

from astropy import constants as cons

from LtU_get_property import get_particle_property_LTU
import arepo_package as arepo_package
from load_data_updated import Filepath, outputpath, h

# -------------------------------------------------------
# Plot settings (the simulations and redshift come from the command line)
# -------------------------------------------------------

half_width = None # Half-width of the plotted region [physical kpc]; None = 5x the larger BH kernel radius
center_on = 'halo' # Centre each panel on the BH's host subhalo ('halo') or on the BH itself ('BH')
proj = (0, 1)      # Axes in the plane of the image (0 = x, 1 = y, 2 = z)
nbins = 150        # Histogram bins per side

# -------------------------------------------------------

RepoDir = os.path.dirname(os.path.abspath(__file__))
outdir = os.path.join(RepoDir, "Plots", "Referee_plots", "Comparing_sims")

XH = 0.76
gamma = 5 / 3

def periodic_offset(pos, center, BoxSize):
    d = pos - center
    return d - BoxSize * np.round(d / BoxSize)

# -------------------------------------------------------
# Most massive BH and its host subhalo
# -------------------------------------------------------

def load_BH_and_host(basedir, sim, z):

    print(f"### Loading BH and host: {sim}", flush = True)

    basePath = os.path.join(basedir, sim, outputpath) + "/"

    BH_Mass,zout = get_particle_property_LTU(basePath,'BH_Mass',p_type=5, desired_redshift=z)

    if (BH_Mass.shape == (1,) and BH_Mass[0] == 0) or (np.abs(zout - z) > 1):
        raise SystemExit(f"{sim}: No BHs at z = {z} (closest snapshot is at z = {zout:.2f})!")

    BH_Hsml,zout = get_particle_property_LTU(basePath,'BH_Hsml',p_type=5, desired_redshift=z)
    BH_Pos,zout  = get_particle_property_LTU(basePath,'Coordinates',p_type=5, desired_redshift=z)

    a = 1.0 / (1.0 + zout)
    length = a / h  # ckpc/h → physical kpc
    mass = 1e10 / h # 1e10 Msun/h → Msun

    most_massive_ind = np.argmax(BH_Mass)

    s = {
        "name": sim,
        "basePath": basePath,
        "length": length,
        "mass": mass,
        "BoxSize": arepo_package.get_box_size(basePath) * length,
        "M_BH": BH_Mass[most_massive_ind] * mass,
        "BH_hsml": BH_Hsml[most_massive_ind] * length,
        "BH_pos": BH_Pos[most_massive_ind] * length,
        "BH_pos_code": BH_Pos[most_massive_ind], # Snapshot units [ckpc/h], for finding the BH again
        "BH_offset": np.nan, # Distance from the host subhalo's centre [kpc]
        "M_DM": np.nan,
        "M_star": np.nan,
    }

    # Host = the subhalo containing the BH, as in load_data_updated.py
    SubhaloLenType = arepo_package.get_subhalo_property(basePath,"SubhaloLenType",z)[0]

    if isinstance(SubhaloLenType, dict): # No subhalos in this snapshot
        host_subhalos = np.array([], dtype=int)
    else:
        host_subhalos = np.flatnonzero(SubhaloLenType[:, 5] > 0)

    halo_pos = None

    if len(host_subhalos) == 0:
        print(f"{sim}: No subhalo contains a BH at z = {z}, host masses will be N/A!", flush = True)
    else:
        if len(host_subhalos) > 1:
            print(f"{sim}: {len(host_subhalos)} subhalos contain BHs at z = {z}, using the one with the largest BH mass!", flush = True)
            SubhaloBHMass = arepo_package.get_subhalo_property(basePath,"SubhaloBHMass",z)[0]
            host_index = host_subhalos[np.argmax(SubhaloBHMass[host_subhalos])]
        else:
            host_index = host_subhalos[0]

        SubhaloMassType = arepo_package.get_subhalo_property(basePath,"SubhaloMassType",z)[0]
        SubhaloPos = arepo_package.get_subhalo_property(basePath,"SubhaloPos",z)[0]
        s["M_DM"] = SubhaloMassType[host_index, 1] * mass
        s["M_star"] = SubhaloMassType[host_index, 4] * mass
        halo_pos = SubhaloPos[host_index] * length
        s["BH_offset"] = np.linalg.norm(periodic_offset(s["BH_pos"], halo_pos, s["BoxSize"]))

    if center_on == 'halo' and halo_pos is not None:
        s["center"] = halo_pos
    else:
        if center_on == 'halo':
            print(f"{sim}: No host subhalo to centre on, centring on the BH instead!", flush = True)
        s["center"] = s["BH_pos"]

    # BH position relative to the centre of the image
    s["BH_rel"] = periodic_offset(s["BH_pos"], s["center"], s["BoxSize"])

    return s

# -------------------------------------------------------
# Gas in the plotted region and inside the BH's kernel
# -------------------------------------------------------

def load_gas(s, z, half_width):

    print(f"### Loading gas: {s['name']}", flush = True)

    basePath = s["basePath"]

    Gas_pos = get_particle_property_LTU(basePath,'Coordinates',p_type=0, desired_redshift=z)[0] * s["length"]

    rel = periodic_offset(Gas_pos, s["center"], s["BoxSize"])
    in_kernel = np.linalg.norm(periodic_offset(Gas_pos, s["BH_pos"], s["BoxSize"]), axis=1) < s["BH_hsml"]
    in_cube = np.all(np.abs(rel) < half_width, axis=1) # Also sets the depth of the projection
    del Gas_pos

    # Only keep the cells that are used, the full box doesn't need to stay in memory
    keep = in_cube | in_kernel
    rel, in_kernel, in_cube = rel[keep], in_kernel[keep], in_cube[keep]

    def load(name):
        return get_particle_property_LTU(basePath,name,p_type=0, desired_redshift=z)[0][keep]

    Gas_Mass = load('Masses') * s["mass"]                   # Msun
    Gas_rho = load('Density') * s["mass"] / s["length"]**3  # Msun/kpc^3
    U = load('InternalEnergy')                              # (km/s)^2
    x_e = load('ElectronAbundance')

    mu = 4 / (1 + 3*XH + 4*XH*x_e) * cons.m_p.cgs.value
    T = (gamma - 1) * (U * 1e10) / cons.k_B.cgs.value * mu  # K

    s["gas_rel"] = rel[in_cube]
    s["gas_mass"] = Gas_Mass[in_cube]

    # Kernel averages: density = total gas mass / total cell volume, temperature is mass-weighted
    m_kernel = Gas_Mass[in_kernel]
    s["N_kernel"] = len(m_kernel)

    if len(m_kernel) == 0:
        print(f"{s['name']}: No gas cells inside the BH kernel, kernel averages will be N/A!", flush = True)
        s["rho_kernel"] = np.nan
        s["T_kernel"] = np.nan
    else:
        s["rho_kernel"] = np.sum(m_kernel) / np.sum(m_kernel / Gas_rho[in_kernel])
        s["T_kernel"] = np.sum(m_kernel * T[in_kernel]) / np.sum(m_kernel)

    if np.any(np.abs(s["BH_rel"]) > half_width):
        print(f"{s['name']}: The BH is outside the plotted region, increase half_width or set center_on = 'BH'!", flush = True)

    print(f"{s['name']}: M_BH = {s['M_BH']:.3e} Msun, M_DM = {s['M_DM']:.3e} Msun, M_star = {s['M_star']:.3e} Msun, "
          f"hsml = {s['BH_hsml']:.3g} kpc, {s['N_kernel']} gas cells in kernel, "
          f"rho = {s['rho_kernel']:.3e} Msun/kpc^3, T = {s['T_kernel']:.3e} K", flush = True)

    x, y, zc = s["BH_pos"]
    xc, yc, zcc = s["BH_pos_code"]
    print(f"{s['name']}: BH position = ({x:.4f}, {y:.4f}, {zc:.4f}) physical kpc "
          f"= ({xc:.4f}, {yc:.4f}, {zcc:.4f}) ckpc/h, {s['BH_offset']:.3g} kpc from the host centre", flush = True)

# -------------------------------------------------------
# Figure
# -------------------------------------------------------

def sci(x):
    """Number as a x 10^b for mathtext"""
    if not np.isfinite(x):
        return r'N/A'
    if x == 0:
        return '0'
    exponent = int(np.floor(np.log10(abs(x))))
    mantissa = x / 10.0**exponent
    if round(mantissa, 1) == 10: # e.g. 9.97 would print as 10.0 x 10^b
        mantissa, exponent = 1.0, exponent + 1
    return rf'{mantissa:.1f}\times10^{{{exponent}}}'

def plot_comparison(sims, z, half_width, title, outname):

    xi, yi = proj
    edges = np.linspace(-half_width, half_width, nbins + 1)
    pixel_area = (edges[1] - edges[0])**2

    # Gas surface density [Msun/kpc^2]
    maps = [np.histogram2d(s["gas_rel"][:, xi], s["gas_rel"][:, yi], bins=(edges, edges),
                           weights=s["gas_mass"])[0].T / pixel_area for s in sims]

    filled = np.concatenate([m[m > 0] for m in maps])
    if len(filled) == 0:
        raise SystemExit("No gas in the plotted region of either simulation, increase half_width!")

    # Same colour scale in both panels; empty pixels get the lowest colour
    norm = LogNorm(vmin=filled.min(), vmax=filled.max())
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad(cmap(0.0))

    fig, axs = plt.subplots(1, 2, figsize=(14,6.5), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.05)
    fig.suptitle(title, size=17)

    for ax, s, m in zip(axs, sims, maps):

        im = ax.pcolormesh(edges, edges, np.ma.masked_equal(m, 0), norm=norm, cmap=cmap, rasterized=True)

        ax.scatter(s["BH_rel"][xi], s["BH_rel"][yi], color='red', s=30, zorder=3, label='BH')
        ax.add_patch(Circle((s["BH_rel"][xi], s["BH_rel"][yi]), s["BH_hsml"], fill=False,
                            edgecolor='red', linewidth=1.5, label='BH kernel'))

        ax.set_xlim(-half_width, half_width)
        ax.set_ylim(-half_width, half_width)
        ax.set_aspect('equal')
        ax.set_title(s["name"], size=15)
        ax.set_xlabel(rf'$\Delta {"xyz"[xi]}~[\rm kpc]$', size=20)

        info = '\n'.join([
            rf"$\rm M_{{BH}} = {sci(s['M_BH'])}~M_\odot$",
            rf"$\rm BH~at~({s['BH_pos'][0]:.2f},~{s['BH_pos'][1]:.2f},~{s['BH_pos'][2]:.2f})~kpc$",
            rf"$\rm ({s['BH_offset']:.3g}~kpc~from~host~centre)$" if np.isfinite(s['BH_offset'])
            else r"$\rm (no~host~subhalo)$",
            rf"$\rm Host:~M_{{DM}} = {sci(s['M_DM'])}~M_\odot,~M_* = {sci(s['M_star'])}~M_\odot$",
            rf"$\rm BH~kernel~(r = {s['BH_hsml']:.3g}~kpc):$",
            rf"$\rm \langle\rho_{{gas}}\rangle = {sci(s['rho_kernel'])}~M_\odot\,kpc^{{-3}}$",
            rf"$\rm \langle T_{{gas}}\rangle = {sci(s['T_kernel'])}~K$",
        ])
        ax.text(0.5, -0.2, info, transform=ax.transAxes, ha='center', va='top', fontsize=15, linespacing=1.5)

    axs[0].set_ylabel(rf'$\Delta {"xyz"[yi]}~[\rm kpc]$', size=20)
    axs[0].text(0.05, 0.95, f"z={z}", transform=axs[0].transAxes, ha="left", va="top", fontsize=25, color="white")
    axs[1].legend(fontsize=13, loc='upper right')

    cbar = fig.colorbar(im, ax=axs, pad=0.02)
    cbar.set_label(r'$\rm \Sigma_{gas}~[M_\odot\,kpc^{-2}]$', size=20)

    fig.savefig(outname, bbox_inches='tight', dpi=200)
    plt.close(fig)

# -------------------------------------------------------
# Run
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Compare the gas around the most massive BH in two simulations.")
    parser.add_argument("--basedir", required=True,
                        help="Directory holding both simulations, absolute or relative to Filepath "
                             "(e.g. Constrained/Repositioning_NoSF)")
    parser.add_argument("--sim1", required=True, help="First simulation, a directory in basedir")
    parser.add_argument("--sim2", required=True, help="Second simulation, a directory in basedir")
    parser.add_argument("--z", required=True, type=float, help="Redshift of the comparison")
    args = parser.parse_args()

    Sim1, Sim2 = args.sim1, args.sim2
    z = int(args.z) if args.z.is_integer() else args.z # z9 rather than z9.0 in the file name

    basedir = os.path.normpath(os.path.join(Filepath, args.basedir)) # Unchanged if already absolute
    label = os.path.relpath(basedir, Filepath) if basedir.startswith(Filepath + os.sep) else os.path.basename(basedir)

    print(f"### Comparing {Sim1} and {Sim2} in {basedir} at z = {z}", flush = True)

    for sim in [Sim1, Sim2]:
        if not os.path.isdir(os.path.join(basedir, sim, outputpath)):
            raise SystemExit(f"No {outputpath} directory for {sim} in {basedir}!")

    sims = [load_BH_and_host(basedir, Sim1, z), load_BH_and_host(basedir, Sim2, z)]

    width = half_width if half_width is not None else 5 * max(s["BH_hsml"] for s in sims)
    print(f"### Plotting a region of half-width {width:.3g} kpc", flush = True)

    for s in sims:
        load_gas(s, z, width)

    os.makedirs(outdir, exist_ok=True)

    outname = os.path.join(outdir, f"{label.replace(os.sep, '_')}_{Sim1}_vs_{Sim2}_z{z}.png")

    plot_comparison(sims, z, width, label, outname)

    print(f"### Saved {outname}", flush = True)
