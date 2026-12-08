import numpy

facecolor = 'white'
edge_color = 'black'
markeredgewidth = 2

# Host stellar masses of the observed AGN [Msun]: mstar, with an error range from lo to hi, at the
# spectroscopic redshift z. Each value is the one quoted by the paper that reports the AGN. Also
# plotted against redshift by plot_halo_growth.py, which imports this table.
jwst_agn_mstar = {
    # Maiolino et al. 2024 (Nature 627, 59) take M* = 8e8 Msun, the extended disk-like component
    # of Tacchella et al. (2023). The range spans log M* = 8.73 +- 0.06 (beagle fit to the prism
    # spectrum) to log M* = 9.1 (NIRCam photometry, Tacchella et al. 2023), both quoted by
    # Bunker et al. 2023 (A&A 677, A88), which gives z = 10.603.
    "GN-z11":        dict(z=10.603, mstar=8e8,     lo=10**8.7, hi=10**9.1),
    # Larson et al. 2023 (ApJL 953, L29), Table 1: log M* = 9.5 +- 0.3 (Prospector), z = 8.679.
    # (Their alternative BPASS fit gives log M* = 9.3 +- 0.1.)
    "CEERS-1019":    dict(z=8.679,  mstar=10**9.5, lo=10**9.2, hi=10**9.8),
    # Napolitano et al. 2025 (ApJ 989, 75): lens-corrected M* = 4.9 (+3.6/-3.2) x 10^8 Msun at the
    # best-fit AGN fraction of 0.3 (3.3 to 7.2 x 10^8 Msun for maximum to no AGN contribution),
    # z = 10.145
    "GHZ9":          dict(z=10.145, mstar=4.9e8,   lo=1.7e8,   hi=8.5e8),
    # Goulding et al. 2023 (ApJL 955, L24): M* = 1.4 (+0.3/-0.4) x 10^8 Msun, z = 10.073
    "UHZ1":          dict(z=10.073, mstar=1.4e8,   lo=1.0e8,   hi=1.7e8),
    # Taylor et al. 2025 (ApJL 989, L7): log M* < 9.0. Their fit gives log M* = 8.9 +- 0.1, which
    # they take as an upper limit since the rest-frame UV may also come from the AGN. z = 9.288
    "CAPERS-LRD-z9": dict(z=9.288,  mstar=1e9,     upper_limit=True),
}

# BH masses (mid, min, max) [Msun], the same as in plot_obs_masses (Plot_observations.py)
bh_mass = {
    "GN-z11":        (10**6.2, 10**5.9, 10**6.4),
    "CEERS-1019":    (10**6.95, 10**6.45, 10**7.35),
    "GHZ9":          (8e7, (8-3.2)*1e7, (8+3.7)*1e7),
    "UHZ1":          (10**7.5, 1e7, 1e8),
    "CAPERS-LRD-z9": (10**((6.65+8.5)/2), 10**6.65, 10**8.5),
}

markers = {
    "GN-z11":        dict(marker='s', ms=10),
    "CEERS-1019":    dict(marker='o', ms=10),
    "GHZ9":          dict(marker='*', ms=15),
    "UHZ1":          dict(marker='^', ms=10),
    "CAPERS-LRD-z9": dict(marker='v', ms=10),
}

# M_BH / M_* error bars span (BH min / M* max) to (BH max / M* min)
def _ratio(BH, Mstar):
        mid = BH[0] / Mstar[0]
        lo, hi = BH[1] / Mstar[2], BH[2] / Mstar[1]
        return mid, [[mid - lo], [hi - mid]]

def plot_obs_mass_ratios(obj, labels=True):
        kwargs = dict(color='black', markerfacecolor=facecolor, markeredgecolor=edge_color, markeredgewidth=markeredgewidth, zorder=1000)
        label = lambda name: name if labels else None

        for name, obs in jwst_agn_mstar.items():
                if obs.get('upper_limit'):
                        # Upper limit on M* -> lower limit on the ratio, plotted at BH mid / M* limit with an upward arrow
                        mid = bh_mass[name][0] / obs['mstar']
                        obj.errorbar([obs['z']], [mid], yerr=[[0], [2*mid]], lolims=True, label=label(name), **markers[name], **kwargs)
                else:
                        mid, err = _ratio(bh_mass[name], (obs['mstar'], obs['lo'], obs['hi']))
                        obj.errorbar([obs['z']], [mid], yerr=err, label=label(name), **markers[name], **kwargs)
