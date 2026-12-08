import numpy

facecolor = 'white'
edge_color = 'black'
markeredgewidth = 2

# Observed high-redshift AGN: spectroscopic redshift z, BH mass (mid, min, max) [Msun], and marker.
# Each value is from the paper that reports the AGN. Plot_observations_nolabel.py and
# Plot_observations_ratio.py (M_BH/M_*, which also holds the host stellar masses) plot this table
# too, and plot_halo_growth.py takes the redshifts and markers from it.
jwst_agn = {
    # Maiolino et al. 2024 (Nature 627, 59): log M_BH = 6.2 +- 0.3. z = 10.603 (Bunker et al. 2023,
    # A&A 677, A88)
    "GN-z11":        dict(z=10.603, bh=(10**6.2, 10**5.9, 10**6.5), marker='s', ms=10),
    # Larson et al. 2023 (ApJL 953, L29), Table 1: log M_BH = 6.95 +- 0.37, z = 8.679
    "CEERS-1019":    dict(z=8.679, bh=(10**6.95, 10**(6.95-0.37), 10**(6.95+0.37)), marker='o', ms=10),
    # Kovacs et al. 2024 (arXiv:2403.14745): M_BH = 8.0 (+3.7/-3.2) x 10^7 Msun for Eddington-limited
    # accretion. z = 10.145 (Napolitano et al. 2025, ApJ 989, 75)
    "GHZ9":          dict(z=10.145, bh=(8e7, (8-3.2)*1e7, (8+3.7)*1e7), marker='*', ms=15),
    # Bogdan et al. 2024 (Nat. Astron. 8, 126): M_BH ~ 10^7 - 10^8 Msun for Eddington-limited
    # accretion, plotted at 10^7.5. z = 10.073 (Goulding et al. 2023, ApJL 955, L24)
    "UHZ1":          dict(z=10.073, bh=(10**7.5, 1e7, 1e8), marker='^', ms=10),
    # Taylor et al. 2025 (ApJL 989, L7): log M_BH = 7.58 +- 0.15, and 6.65 - 8.50 with the
    # systematic uncertainties (the range shown). z = 9.288
    "CAPERS-LRD-z9": dict(z=9.288, bh=(10**7.58, 10**6.65, 10**8.5), marker='v', ms=10),
}

def plot_obs_bh_masses(obj, labels=True):
        """The BH masses of jwst_agn against redshift (labelled if labels), and the z~6-7 QSOs."""
        for name, agn in jwst_agn.items():
                mid, lo, hi = agn['bh']
                obj.errorbar([agn['z']], [mid], yerr=[[mid - lo], [hi - mid]], marker=agn['marker'], ms=agn['ms'],
                             color='black', label=name if labels else None, markerfacecolor=facecolor,
                             markeredgecolor=edge_color, markeredgewidth=markeredgewidth, zorder=1000)
        data=numpy.loadtxt('/home/whm4dg/observational_data/z6_QSO.txt')
        mask = data[:,1] > 1e9
        obj.errorbar(data[:,0][mask],data[:,1][mask], color='grey',alpha=0.4, linewidth=0,ms=5,marker='o', zorder=0, label=r'$z\sim6-7$ QSO')

def plot_obs_masses(obj):
        plot_obs_bh_masses(obj, labels=True)
