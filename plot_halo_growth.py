"""
Make the two-panel figure of the halo mass (top) and stellar mass (bottom) of the most massive
halo against redshift in the three ICs (Large, Medium and Small halo), as in
Plots/Halo_stellar_mass_comparison.png (the "Halo growth histories" cells of
LtU_Accretion_Paper_Figs.ipynb), but for the fiducial Bondi, AGN + full stellar feedback NoSF run of
each IC (Bondi_AGN_stellar_strict_Repo_NoSF). The figure also shows:
  - the Weinberger et al. (2025) run (red dashed)
  - top:    the minimum host halo mass of z~6 quasars (Eilers et al. 2024)
  - bottom: the host stellar masses of the JWST AGN GN-z11, CEERS-1019, GHZ9, UHZ1 and
            CAPERS-LRD-z9, at their spectroscopic redshifts, and of z~6 quasar hosts

Nothing is read from the simulations here: run load_halo_growth.py first (submit_halo_growth.sh),
which saves output/halo_growth_histories_{run}.hdf5. Runs that haven't reached z = 6 are left out
(e.g. Small_Uniform's Bondi_AGN_stellar_strict_Repo_NoSF, which has no outputs yet). Their line
appears once the run has finished and load_halo_growth.py has been rerun; this script says so in
the log when a left-out run has since finished.

Saves Plots/Referee_plots/Halo_stellar_mass_comparison_{run}.png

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

# -------------------------------------------------------
# Observations
# -------------------------------------------------------

# Host stellar masses of the JWST AGN [Msun]: mstar, with error bars from lo to hi, at the
# spectroscopic redshift z. Each value is the one quoted by the paper that reports the AGN.
jwst_agn = {
    # Maiolino et al. 2024 (Nature 627, 59) take M* = 8e8 Msun, the extended disk-like component
    # of Tacchella et al. (2023). The error bar spans log M* = 8.73 +- 0.06 (beagle fit to the
    # prism spectrum) to log M* = 9.1 (NIRCam photometry, Tacchella et al. 2023), both quoted by
    # Bunker et al. 2023 (A&A 677, A88), which gives z = 10.603.
    "GN-z11":        dict(z=10.603, mstar=8e8,       lo=10**8.7, hi=10**9.1, marker='s', ms=10),
    # Larson et al. 2023 (ApJL 953, L29), Table 1: log M* = 9.5 +- 0.3 (Prospector), z = 8.679
    "CEERS-1019":    dict(z=8.679,  mstar=10**9.5,   lo=10**9.2, hi=10**9.8, marker='o', ms=10),
    # Napolitano et al. 2025 (ApJ 989, 75): lens-corrected M* = 4.9 (+3.6/-3.2) x 10^8 Msun at the
    # best-fit AGN fraction of 0.3 (3.3 to 7.2 x 10^8 Msun for maximum to no AGN contribution),
    # z = 10.145
    "GHZ9":          dict(z=10.145, mstar=4.9e8,     lo=1.7e8,   hi=8.5e8,   marker='*', ms=15),
    # Goulding et al. 2023 (ApJL 955, L24): M* = 1.4 (+0.3/-0.4) x 10^8 Msun, z = 10.073
    "UHZ1":          dict(z=10.073, mstar=1.4e8,     lo=1.0e8,   hi=1.7e8,   marker='^', ms=10),
    # Taylor et al. 2025 (ApJL 989, L7): log M* < 9.0. Their fit gives log M* = 8.9 +- 0.1, which
    # they take as an upper limit since the rest-frame UV may also come from the AGN. z = 9.288
    "CAPERS-LRD-z9": dict(z=9.288,  mstar=1e9,       upper_limit=True,       marker='v', ms=10),
}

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

    for name, obj in jwst_agn.items():
        if obj.get('upper_limit'):
            # Arrow down from the limit, half a dex long
            yerr = [[obj['mstar'] * (1 - 10**-0.5)], [0]]
        else:
            yerr = [[obj['mstar'] - obj['lo']], [obj['hi'] - obj['mstar']]]
        axs[1].errorbar(obj['z'], obj['mstar'], yerr=yerr, uplims=obj.get('upper_limit', False),
                        marker=obj['marker'], ms=obj['ms'], label=name, **obs_style)

    axs[1].scatter(qso_mstar['z'], qso_mstar['mstar'], label=r'$z\sim6$ QSO hosts', color='k')

# -------------------------------------------------------
# Plot
# -------------------------------------------------------

def plot(zs, runs, outname, include_unfinished=False):

    fig, axs = plt.subplots(2, 1, figsize=(5.5, 8), sharex=True)

    for key, style in lines.items():
        if key not in runs:
            continue
        data = runs[key]
        if not data['finished'] and not include_unfinished:
            print(f"### Leaving out {key} ({data['run']}): it hadn't reached z = {zs.min()} when it was loaded", flush = True)
            if os.path.isfile(os.path.join(data['run'], outputpath, 'end')):
                print(f"    {data['run']} has finished since, rerun load_halo_growth.py to add it!", flush = True)
            continue

        style = dict(style)
        axs[0].plot(zs, data['HaloMass'], **style)
        style.pop('label')
        axs[1].plot(zs, data['StellarMass'], **style)

    plot_observations(axs)

    axs[0].set_yscale("log")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("Redshift")
    axs[0].set_ylabel(r"Halo mass [M$_\odot$]")
    axs[1].set_ylabel(r"Stellar mass [M$_\odot$]")

    axs[0].legend(fontsize=13, markerfirst=False)
    axs[1].legend(fontsize=12, markerfirst=False)

    axs[0].set_yticks([1e8,1e9,1e10,1e11,1e12], labels=[r'$10^8$',r'$10^9$',r'$10^{10}$',r'$10^{11}$',r'$10^{12}$'])
    axs[1].set_yticks([1e5,1e7,1e9,1e11], labels=[r'$10^5$',r'$10^7$',r'$10^9$',r'$10^{11}$'])

    fig.tight_layout()
    fig.subplots_adjust(hspace=0)
    fig.savefig(outname, bbox_inches='tight')
    plt.close(fig)

def print_table(zs, runs):
    """Log the plotted halo and stellar masses."""
    keys = [k for k in lines if k in runs]
    print("\n   z  " + "".join(f"{k + ' M_halo':>20}{k + ' M_*':>17}" for k in keys), flush = True)
    for i, z in enumerate(zs):
        print(f"{z:4.0f}  " + "".join(f"{runs[k]['HaloMass'][i]:20.3e}{runs[k]['StellarMass'][i]:17.3e}" for k in keys), flush = True)
    print("", flush = True)

# -------------------------------------------------------
# Command line
# -------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Plot the halo and stellar mass of the most massive halo against redshift in each IC.")
    parser.add_argument("--run", default=default_run,
                        help="Run read in each IC's base directory by load_halo_growth.py (default: %(default)s)")
    parser.add_argument("--include-unfinished", action="store_true",
                        help="Also draw runs that haven't reached z = 6, as far as they've got")
    parser.add_argument("--outdir", default=os.path.join(RepoDir, "Plots", "Referee_plots"),
                        help="Directory to save the figure in (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    outname = os.path.join(args.outdir, f"Halo_stellar_mass_comparison_{args.run}.png")

    zs, runs = read_halo_growth(args.run)
    print_table(zs, runs)
    plot(zs, runs, outname, args.include_unfinished)

    print(f"### Saved {outname}", flush = True)
