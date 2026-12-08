"""
Print a table of the BH masses at z = 6 (or --z) of the 12 strict runs in a base directory, from
the file load_data_updated.py saved for it (e.g. output/Constrained_Repositioning_NoSF.hdf5), so
no snapshots are read. The mass is that of each run's most massive BH, the one load_data_updated.py
follows.

Usage:
    python print_BH_masses.py constrained            # Constrained/Repositioning_NoSF
    python print_BH_masses.py zoom small             # Zooms/ and Small_Uniform/Repositioning_NoSF
    python print_BH_masses.py Constrained/Repositioning --z 8
"""
import argparse

import numpy as np

from load_data_updated import read_box, data_file, resolve, panel_runs, group_labels, subnames

# Short names for the Repositioning_NoSF base directories
shortcuts = {
    "constrained":   "Constrained/Repositioning_NoSF",
    "large":         "Constrained/Repositioning_NoSF",
    "zoom":          "Zooms/Repositioning_NoSF",
    "zooms":         "Zooms/Repositioning_NoSF",
    "medium":        "Zooms/Repositioning_NoSF",
    "small":         "Small_Uniform/Repositioning_NoSF",
    "small_uniform": "Small_Uniform/Repositioning_NoSF",
    "uniform":       "Small_Uniform/Repositioning_NoSF",
}

def fmt(m):
    """BH mass [Msun] and its log10, or a note if the run has none."""
    return f"{m:.3e} ({np.log10(m):5.2f})" if np.isfinite(m) and m > 0 else "no BH / not run"

def print_box(arg, z):
    saved = read_box(arg, [z])
    masses = {label: {model: saved[label][model]["Masses"][0] for model in subnames} for label in group_labels}

    print(f"\n{resolve(arg)[1]}: most massive BH at z = {z:g}, M_BH [Msun] (log10)")
    print(f"from {data_file(arg)}\n")

    width = 22
    print(f"{'Runs':<20}" + "".join(f"{model:<{width}}" for model in subnames))
    print("-" * (20 + width * len(subnames)))
    for label in group_labels:
        print(f"{panel_runs[label]:<20}" + "".join(f"{fmt(masses[label][model]):<{width}}" for model in subnames))

    found = np.array([m for row in masses.values() for m in row.values()])
    found = found[np.isfinite(found) & (found > 0)]
    if found.size:
        print(f"\n{found.size}/{len(group_labels) * len(subnames)} runs have a BH: "
              f"from {found.min():.3e} to {found.max():.3e} Msun, median {np.median(found):.3e} Msun")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Print the BH masses at one redshift of the 12 strict runs "
                                                 "in each base directory, from load_data_updated.py's files.")
    parser.add_argument("boxes", nargs="+",
                        help=f"{', '.join(shortcuts)} (the Repositioning_NoSF runs), or a base directory, "
                             "absolute or relative to Filepath (e.g. Constrained/Repositioning)")
    parser.add_argument("--z", type=float, default=6, help="Redshift (default: %(default)s)")
    args = parser.parse_args()

    for box in args.boxes:
        print_box(shortcuts.get(box.lower(), box), args.z)
