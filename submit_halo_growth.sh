#!/bin/bash
#SBATCH -J halo_growth
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
##SBATCH --mem=8000
#SBATCH --time=01:00:00
#SBATCH -p interactive # standard
#SBATCH --output=logs/halo_growth_%j.out
#SBATCH --error=logs/halo_growth_%j.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=FAIL

# Total and stellar mass of the most massive halo against redshift in the three ICs, with the
# JWST AGN and z~6 QSO host masses, for the most massive FoF group
# (Plots/Referee_plots/Halo_stellar_mass_comparison_{RUN}.png) and that group's central SUBFIND
# subhalo (..._{RUN}_Subfind.png)

# --- Change this here! --- #
# Run read in each IC's base directory ({Constrained,Zooms,Small_Uniform}/Repositioning_NoSF)
RUN="Bondi_AGN_stellar_strict_Repo_NoSF"
# 1: read the group catalogs into output/halo_growth_histories_${RUN}.hdf5 first (needed the first
#    time, again whenever a run has got further, e.g. once Small_Uniform's run finishes, and for
#    files saved before the central subhalo masses were added);
# 0: only replot that file
LOAD=1

# Slurm copies this script when the job is submitted, so these can be changed and
# the script resubmitted while earlier jobs are still queued or running

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

if [ "$LOAD" -eq 1 ]; then
    $PYTHON load_halo_growth.py --run $RUN || exit 1
fi

# Runs that haven't reached z = 6 are left out (add --include-unfinished to draw them anyway)
$PYTHON plot_halo_growth.py --run $RUN
