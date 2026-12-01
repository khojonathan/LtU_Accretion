"""
Compare the gas around the most massive BH in two simulations at one redshift.

Each panel is a 2D histogram of the gas (projected gas surface density) with a point at
the BH's position and a circle marking its kernel (BH_Hsml). Under each panel are the BH
mass, the dark matter and stellar masses of the BH's host, and the average gas density
and temperature inside the BH's kernel.

Nothing is read from the simulations here: load_compare_sims.py saves the data for the same
arguments first (submit_compare_sims.sh runs both). The base directory, simulations and
redshift are set in submit_compare_sims.sh and passed on the command line:
    python plot_compare_sims.py --basedir Constrained/Repositioning_NoSF \
        --sim1 FF_AGN_stellar_strict_Repo_NoSF --sim2 Bondi_AGN_stellar_strict_Repo_NoSF --z 9

Saves Plots/Referee_plots/Comparing_sims/{basedir}_{Sim1}_vs_{Sim2}_z{z}.png, with the "/"
in a relative basedir replaced by "_" (e.g. Constrained_Repositioning_NoSF_...)
"""
import os
import numpy as np

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle

from load_compare_sims import data_file, read, parse_args, z_tag

# -------------------------------------------------------
# Plot settings (the region size and centring are set in load_compare_sims.py)
# -------------------------------------------------------

proj = (0, 1)      # Axes in the plane of the image (0 = x, 1 = y, 2 = z)
nbins = 150        # Histogram bins per side

# -------------------------------------------------------

RepoDir = os.path.dirname(os.path.abspath(__file__))
outdir = os.path.join(RepoDir, "Plots", "Referee_plots", "Comparing_sims")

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

    args = parse_args("Compare the gas around the most massive BH in two simulations, "
                      "from load_compare_sims.py's data.").parse_args()

    fname = data_file(args.basedir, args.sim1, args.sim2, args.z)
    if not os.path.isfile(fname):
        raise SystemExit(f"No {fname}: run load_compare_sims.py with the same arguments first!")

    sims, z, width, label = read(fname)
    z = z_tag(z)

    os.makedirs(outdir, exist_ok=True)
    outname = os.path.join(outdir, os.path.basename(fname).replace(".hdf5", ".png"))

    print(f"### Plotting {fname}, a region of half-width {width:.3g} kpc", flush = True)
    plot_comparison(sims, z, width, label, outname)

    print(f"### Saved {outname}", flush = True)
