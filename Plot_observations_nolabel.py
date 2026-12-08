from Plot_observations import plot_obs_bh_masses

# The observed AGN of Plot_observations.py without legend labels (the z~6-7 QSOs keep theirs)
def plot_obs_masses_nolabel(obj):
        plot_obs_bh_masses(obj, labels=False)
