"""
Make the two-panel figure of the total mass (top) and stellar mass (bottom) of the most massive
halo against redshift in the three ICs (Large, Medium and Small halo), as in
Plots/Halo_stellar_mass_comparison.png (the "Halo growth histories" cells of
LtU_Accretion_Paper_Figs.ipynb), but for the fiducial Bondi, AGN + full stellar feedback NoSF run of
each IC (Bondi_AGN_stellar_strict_Repo_NoSF). The figure also shows:
  - the Weinberger et al. (2025) run (red dashed)
  - top:    the minimum host halo mass of z~6 quasars (Eilers et al. 2024)
  - bottom: the host stellar masses of the JWST AGN GN-z11, CEERS-1019, GHZ9, UHZ1 and
            CAPERS-LRD-z9, at their spectroscopic redshifts, and of z~6 quasar hosts

Two versions are made, with the same observations in both:
  - FoF:     GroupMass and GroupMassType[:, 4] of the most massive FoF group (as in the paper figure)
  - SUBFIND: SubhaloMass and SubhaloMassType[:, 4] of that FoF group's central subhalo

Nothing is read from the simulations here: run load_halo_growth.py first (submit_halo_growth.sh),
which saves output/halo_growth_histories_{run}.hdf5. Runs that haven't reached z = 6 are left out
(e.g. Small_Uniform's Bondi_AGN_stellar_strict_Repo_NoSF, which has no outputs yet). Their line
appears once the run has finished and load_halo_growth.py has been rerun; this script says so in
the log when a left-out run has since finished.

Saves Plots/Referee_plots/Halo_stellar_mass_comparison_{run}.png (FoF) and
Plots/Referee_plots/Halo_stellar_mass_comparison_{run}_Subfind.png (SUBFIND)

Usage (see submit_halo_growth.sh):
    python plot_halo_growth.py
    python plot_halo_growth.py --run Bondi_AGN_lowstellar_strict_Repo_NoSF
    python plot_halo_growth.py --include-unfinished    # also draw runs that haven't reached z = 6
"""
import argparse
import os
import sys

sys.path.append('/home/yja6qa/torreylabtools/')
import helpers # Plot style

import numpy as np

import matplotlib
matplotlib.use('Agg') # No display on compute nodes
import matplotlib.pyplot as plt

from load_halo_growth import RepoDir, default_run, outputpath, read_halo_growth
from Plot_observations import jwst_agn
from Plot_observations_ratio import jwst_agn_mstar

# -------------------------------------------------------
# Simulations
# -------------------------------------------------------

# Shades of the three ICs, as in the paper figure
blues = plt.get_cmap("Blues")(np.linspace(0.4, 1.0, 3))

# Lines, in the order drawn (and listed in the legend)
lines = {
    "large":      dict(label='Large halo',             color=blues[2], lw=1.5),
    "medium":     dict(label='Medium halo',            color=blues[1], lw=3),
    "small":      dict(label='Small halo',             color=blues[0], lw=5),
    "weinberger": dict(label='Weinberger et al. 2025', color='red',    lw=1.5, ls='--'),
}

# The two versions of the figure: datasets of load_halo_growth.py's file plotted in the top (total
# mass) and bottom (stellar mass) panels, the top panel's y label, and the file name's tag
versions = {
    "fof":     dict(mass="HaloMass",    mstar="StellarMass",        tag="",
                    ylabel=r"Halo mass [M$_\odot$]"),
    "subfind": dict(mass="CentralSubhaloMass", mstar="CentralSubhaloStellarMass", tag="_Subfind",
                    ylabel=r"Subhalo mass [M$_\odot$]"),
}

# -------------------------------------------------------
# Observations
# -------------------------------------------------------

# Host stellar masses of the JWST AGN are imported as jwst_agn_mstar (values and sources in
# Plot_observations_ratio.py, shared with the M_BH/M_* figure), and their spectroscopic redshifts and
# markers as jwst_agn (Plot_observations.py)

# Minimum host halo mass of z~6 quasars from quasar-[OIII] emitter clustering, Eilers et al. 2024
# (ApJ 974, 275): log M_halo,min = 12.43 (+0.13/-0.15) at a mean redshift of 6.25
qso_mhalo = dict(z=6.25, log_m=12.43, err_hi=0.13, err_lo=0.15)

# Host stellar masses of z~6 quasars, digitized as in LtU_Accretion_Paper_Figs.ipynb
qso_mstar = dict(z=[6.2052980132450335, 6.384105960264901], mstar=[42621588290.15325, 65285211411.27847])

obs_style = dict(color='black', markerfacecolor='white', markeredgecolor='black', markeredgewidth=2,
                 ls='none', zorder=1000)

def plot_observations(axs):

    m, hi, lo = 10**qso_mhalo['log_m'], 10**qso_mhalo['err_hi'], 10**qso_mhalo['err_lo']
    axs[0].errorbar(qso_mhalo['z'], m, yerr=[[m - m / lo], [m * hi - m]], color='k', marker='.', ms=10,
                    label='$z\\sim6$ QSO hosts\nEilers et al. 2024')

    for name, obj in jwst_agn_mstar.items():
        agn = jwst_agn[name]
        if obj.get('upper_limit'):
            # Arrow down from the limit, half a dex long
            yerr = [[obj['mstar'] * (1 - 10**-0.5)], [0]]
        else:
            yerr = [[obj['mstar'] - obj['lo']], [obj['hi'] - obj['mstar']]]
        axs[1].errorbar(agn['z'], obj['mstar'], yerr=yerr, uplims=obj.get('upper_limit', False),
                        marker=agn['marker'], ms=agn['ms'], label=name, **obs_style)

    axs[1].scatter(qso_mstar['z'], qso_mstar['mstar'], label=r'$z\sim6$ QSO hosts', color='k')

# -------------------------------------------------------
# Plot
# -------------------------------------------------------

def drawn_runs(zs, runs, include_unfinished=False):
    """Keys of the runs to draw, in the order of lines; logs the unfinished ones left out."""
    keys = []
    for key in lines:
        if key not in runs:
            continue
        data = runs[key]
        if not data['finished'] and not include_unfinished:
            print(f"### Leaving out {key} ({data['run']}): it hadn't reached z = {zs.min()} when it was loaded", flush = True)
            if os.path.isfile(os.path.join(data['run'], outputpath, 'end')):
                print(f"    {data['run']} has finished since, rerun load_halo_growth.py to add it!", flush = True)
            continue
        keys.append(key)
    return keys

def plot(zs, runs, keys, version, outname):

    v = versions[version]
    fig, axs = plt.subplots(2, 1, figsize=(5.5, 8), sharex=True)

    for key in keys:
        style = dict(lines[key])
        axs[0].plot(zs, runs[key][v['mass']], **style)
        style.pop('label')
        axs[1].plot(zs, runs[key][v['mstar']], **style)

    plot_observations(axs)

    axs[0].set_yscale("log")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("Redshift")
    axs[0].set_ylabel(v['ylabel'])
    axs[1].set_ylabel(r"Stellar mass [M$_\odot$]")

    axs[0].legend(fontsize=13, markerfirst=False)
    axs[1].legend(fontsize=12, markerfirst=False)

    axs[0].set_yticks([1e8,1e9,1e10,1e11,1e12], labels=[r'$10^8$',r'$10^9$',r'$10^{10}$',r'$10^{11}$',r'$10^{12}$'])
    axs[1].set_yticks([1e5,1e7,1e9,1e11], labels=[r'$10^5$',r'$10^7$',r'$10^9$',r'$10^{11}$'])

    fig.tight_layout()
    fig.subplots_adjust(hspace=0)
    fig.savefig(outname, bbox_inches='tight')
    plt.close(fig)

def print_table(zs, runs, version):
    """Log the total and stellar masses of one version of the figure, for every loaded run."""
    v = versions[version]
    keys = [k for k in lines if k in runs]
    print(f"\n### {version}: {v['mass']} and {v['mstar']}", flush = True)
    print("   z  " + "".join(f"{k + ' M_tot':>20}{k + ' M_*':>17}" for k in keys), flush = True)
    for i, z in enumerate(zs):
        print(f"{z:4.0f}  " + "".join(f"{runs[k][v['mass']][i]:20.3e}{runs[k][v['mstar']][i]:17.3e}" for k in keys), flush = True)
    print("", flush = True)

# -------------------------------------------------------
# Command line
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Plot the total and stellar mass of the most massive FoF group and its central subhalo against redshift in each IC.")
    parser.add_argument("--run", default=default_run,
                        help="Run read in each IC's base directory by load_halo_growth.py (default: %(default)s)")
    parser.add_argument("--include-unfinished", action="store_true",
                        help="Also draw runs that haven't reached z = 6, as far as they've got")
    parser.add_argument("--outdir", default=os.path.join(RepoDir, "Plots", "Referee_plots"),
                        help="Directory to save the figures in (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    zs, runs = read_halo_growth(args.run)

    # Files from before the central subhalo datasets were added
    needed = {d for v in versions.values() for d in (v['mass'], v['mstar'])}
    if any(d not in data for data in runs.values() for d in needed):
        raise SystemExit(f"No central subhalo masses saved for {args.run}, rerun load_halo_growth.py --run {args.run} (submit_halo_growth.sh)!")

    keys = drawn_runs(zs, runs, args.include_unfinished)

    for version, v in versions.items():
        outname = os.path.join(args.outdir, f"Halo_stellar_mass_comparison_{args.run}{v['tag']}.png")
        print_table(zs, runs, version)
        plot(zs, runs, keys, version, outname)
        print(f"### Saved {outname}", flush = True)
