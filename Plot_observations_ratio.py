import numpy

facecolor = 'white'
edge_color = 'black'
markeredgewidth = 2

# M_BH / M_* for the observed AGN in Plot_observations.py.
# BH masses (mid, min, max) are the same as in plot_obs_masses.
# Stellar masses (mid, min, max):
#   GN-z11:        log(M*/Msun) = 8.7 - 9.1           -> mid 10^8.9 (log midpoint)
#   CEERS-1019:    10^9.3 Msun                        -> no range given, BH errors only
#   GHZ9:          3.3 - 7.2 x 10^8 Msun (max/null AGN contribution) -> log midpoint
#   UHZ1:          1.4 x 10^8 Msun                    -> no range given, BH errors only
#   CAPERS-LRD-z9: M* < 10^9 Msun                     -> lower limit on the ratio
# Error bars span (BH min / M* max) to (BH max / M* min).

def _ratio(BH, Mstar):
        mid = BH[0] / Mstar[0]
        lo, hi = BH[1] / Mstar[2], BH[2] / Mstar[1]
        return mid, [[mid - lo], [hi - mid]]

def plot_obs_mass_ratios(obj, labels=True):
        kwargs = dict(color='black', markerfacecolor=facecolor, markeredgecolor=edge_color, markeredgewidth=markeredgewidth, zorder=1000)
        label = lambda name: name if labels else None

        mid, err = _ratio((10**6.2, 10**5.9, 10**6.4), (10**8.9, 10**8.7, 10**9.1))
        obj.errorbar([10.6], [mid], yerr=err, marker='s', ms=10, label=label('GN-z11'), **kwargs)

        mid, err = _ratio((10**6.95, 10**6.45, 10**7.35), (10**9.3, 10**9.3, 10**9.3))
        obj.errorbar([8.7], [mid], yerr=err, marker='o', ms=10, label=label('CEERS-1019'), **kwargs)

        Mstar_mid = 10**((numpy.log10(3.3e8) + numpy.log10(7.2e8)) / 2)
        mid, err = _ratio((8e7, (8-3.2)*1e7, (8+3.7)*1e7), (Mstar_mid, 3.3e8, 7.2e8))
        obj.errorbar([10], [mid], yerr=err, marker='*', ms=15, label=label('GHZ9'), **kwargs)

        mid, err = _ratio((10**7.5, 1e7, 1e8), (1.4e8, 1.4e8, 1.4e8))
        obj.errorbar([10.3], [mid], yerr=err, marker='^', ms=10, label=label('UHZ1'), **kwargs)

        # Upper limit on M* -> lower limit on the ratio, plotted at BH mid / 10^9 with an upward arrow
        mid = 10**((6.65+8.5)/2) / 1e9
        obj.errorbar([9.22], [mid], yerr=[[0], [2*mid]], lolims=True, marker='v', ms=10, label=label('CAPERS-LRD-z9'), **kwargs)
