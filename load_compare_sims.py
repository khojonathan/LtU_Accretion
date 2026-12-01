"""
Read the gas around the most massive BH in two simulations at one redshift, for
plot_compare_sims.py.

For each simulation it saves the BH (mass, position, kernel radius BH_Hsml), its host subhalo's
dark matter and stellar masses, the gas cells in a cube around the centre (for the projected gas
surface density map), and the average gas density and temperature inside the BH's kernel.

Both simulations live in the same base directory ({basedir}/{sim}/output/), e.g.
Constrained/Repositioning or Small_Uniform/Repositioning_NoSF. A relative base directory is
taken relative to Filepath in load_data_updated.py. The BH and its host are picked the same
way as in load_data_updated.py: the most massive BH, and the subhalo holding it.

Saves output/Comparing_sims/{basedir}_{Sim1}_vs_{Sim2}_z{z}.hdf5, with the "/" in a relative
basedir replaced by "_". The base directory, simulations and redshift are set in
submit_compare_sims.sh, which then runs plot_compare_sims.py on the same arguments:
    python load_compare_sims.py --basedir Constrained/Repositioning_NoSF \
        --sim1 FF_AGN_stellar_strict_Repo_NoSF --sim2 Bondi_AGN_stellar_strict_Repo_NoSF --z 9
An existing file is kept unless --overwrite is given, so a comparison is only read once.
"""
import argparse
import os

import h5py
import numpy as np

from astropy import constants as cons

from LtU_get_property import get_particle_property_LTU
import arepo_package as arepo_package
from load_data_updated import outputpath, h, resolve, host_subhalo

# -------------------------------------------------------
# Settings (the simulations and redshift come from the command line)
# -------------------------------------------------------

half_width = None # Half-width of the saved and plotted region [physical kpc]; None = 5x the larger BH kernel radius
center_on = 'halo' # Centre each panel on the BH's host subhalo ('halo') or on the BH itself ('BH')

# -------------------------------------------------------

RepoDir = os.path.dirname(os.path.abspath(__file__))
datadir = os.path.join(RepoDir, "output", "Comparing_sims")

XH = 0.76
gamma = 5 / 3

# Saved for each simulation: scalars as attributes, arrays as datasets
scalar_keys = ["name", "M_BH", "BH_hsml", "BH_offset", "M_DM", "M_star", "N_kernel", "rho_kernel", "T_kernel"]
array_keys = ["BH_pos", "BH_pos_code", "BH_rel", "gas_rel", "gas_mass"]

def periodic_offset(pos, center, BoxSize):
    d = pos - center
    return d - BoxSize * np.round(d / BoxSize)

def z_tag(z):
    """z9 rather than z9.0 in file names."""
    return int(z) if float(z).is_integer() else z

def data_file(basedir_arg, sim1, sim2, z):
    """output/Comparing_sims/{basedir}_{sim1}_vs_{sim2}_z{z}.hdf5"""
    label = resolve(basedir_arg)[1].replace(os.sep, '_')
    return os.path.join(datadir, f"{label}_{sim1}_vs_{sim2}_z{z_tag(z)}.hdf5")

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

    # Host = the subhalo holding the BH, as in load_data_updated.py
    host_index, subs = host_subhalo(basePath, z, most_massive_ind, BH_Mass[most_massive_ind],
                                    ['SubhaloMassType', 'SubhaloPos'], sim)

    halo_pos = None

    if host_index < 0:
        print(f"{sim}: No host subhalo at z = {z}, host masses will be N/A!", flush = True)
    else:
        s["M_DM"] = subs['SubhaloMassType'][host_index, 1] * mass
        s["M_star"] = subs['SubhaloMassType'][host_index, 4] * mass
        halo_pos = subs['SubhaloPos'][host_index] * length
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
# Saving and reading (reading is used by plot_compare_sims.py)
# -------------------------------------------------------

def save(fname, sims, z, width, title):
    with h5py.File(fname, 'w') as f:
        f.attrs['z'] = z
        f.attrs['half_width'] = width
        f.attrs['title'] = title
        for i, s in enumerate(sims, 1):
            g = f.create_group(f"sim{i}")
            for key in scalar_keys:
                g.attrs[key] = s[key]
            for key in array_keys:
                g.create_dataset(key, data=s[key])

def read(fname):
    """The two simulations' data, the redshift, the half-width of the region and the title."""
    with h5py.File(fname, 'r') as f:
        sims = []
        for i in (1, 2):
            g = f[f"sim{i}"]
            s = {key: g.attrs[key] for key in scalar_keys}
            s.update({key: g[key][:] for key in array_keys})
            sims.append(s)
        return sims, f.attrs['z'], f.attrs['half_width'], str(f.attrs['title'])

# -------------------------------------------------------
# Run
# -------------------------------------------------------

def parse_args(description):
    """Command line shared with plot_compare_sims.py."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--basedir", required=True,
                        help="Directory holding both simulations, absolute or relative to Filepath "
                             "(e.g. Constrained/Repositioning_NoSF)")
    parser.add_argument("--sim1", required=True, help="First simulation, a directory in basedir")
    parser.add_argument("--sim2", required=True, help="Second simulation, a directory in basedir")
    parser.add_argument("--z", required=True, type=float, help="Redshift of the comparison")
    return parser

if __name__ == "__main__":

    parser = parse_args("Read the gas around the most massive BH in two simulations, for plot_compare_sims.py.")
    parser.add_argument("--overwrite", action="store_true", help="Read the simulations again even if the data file exists")
    args = parser.parse_args()

    Sim1, Sim2 = args.sim1, args.sim2
    z = z_tag(args.z)
    basedir, label = resolve(args.basedir)
    fname = data_file(args.basedir, Sim1, Sim2, z)

    if os.path.isfile(fname) and not args.overwrite:
        print(f"### {fname} exists, not reading the simulations again (--overwrite to redo)", flush = True)
        raise SystemExit(0)

    print(f"### Comparing {Sim1} and {Sim2} in {basedir} at z = {z}", flush = True)

    for sim in [Sim1, Sim2]:
        if not os.path.isdir(os.path.join(basedir, sim, outputpath)):
            raise SystemExit(f"No {outputpath} directory for {sim} in {basedir}!")

    sims = [load_BH_and_host(basedir, Sim1, z), load_BH_and_host(basedir, Sim2, z)]

    width = half_width if half_width is not None else 5 * max(s["BH_hsml"] for s in sims)
    print(f"### Saving a region of half-width {width:.3g} kpc", flush = True)

    for s in sims:
        load_gas(s, z, width)

    os.makedirs(datadir, exist_ok=True)
    save(fname, sims, z, width, label)

    print(f"### Saved {fname}", flush = True)
