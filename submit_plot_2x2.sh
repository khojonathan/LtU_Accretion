#!/bin/bash
#SBATCH -J plot_2x2
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4000
#SBATCH --time=00:20:00
#SBATCH -p standard
#SBATCH --output=logs/plot_2x2_%j.out
#SBATCH --error=logs/plot_2x2_%j.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=FAIL

# Only plots the data saved in output/ by submit_load_data.sh (load_data_updated.py and
# extract_lenient_data.py), so run that first for the same BASEPATHS

# --- Change this here! --- #
# Directories holding the 12 runs ({Bondi,FF,modFF}_{AGN,noAGN}_{stellar,lowstellar}_strict*),
# absolute or relative to /project/torrey-group/jkho/LtU_accretion. One figure per directory;
# the box (seed mass, labels) is read from the first part of the path.
# e.g. Constrained/Repositioning_NoSF, Zooms/Repositioning_NoSF, Small_Uniform/Repositioning_NoSF,
#      Constrained/Repositioning, Low_mass_seeds/Repositioning
BASEPATHS="Constrained/Repositioning_NoSF Zooms/Repositioning_NoSF Small_Uniform/Repositioning_NoSF"

# Slurm copies this script when the job is submitted, so BASEPATHS can be changed and
# the script resubmitted while earlier jobs are still queued or running

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

$PYTHON plot_2x2_growth.py $BASEPATHS

# M_BH/M_* vs redshift, with the box's lenient seeding runs dashed in the AGN, Full Stellar panel
# (lenient runs set in plot_Mbh_Mstar.py; add --no-lenient to leave them out).
# MSTAR: M_* from the BH's FoF group ("fof") or SUBFIND subhalo ("subfind"), or "fof subfind" for
# both; the figure names end in _FoF_comparison.png / _Subfind_comparison.png
MSTAR="fof"
for m in $MSTAR; do
    $PYTHON plot_Mbh_Mstar.py $BASEPATHS --mstar $m
done
