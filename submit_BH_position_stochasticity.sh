#!/bin/bash
#SBATCH -J BH_positions
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32000
#SBATCH --time=01:00:00
#SBATCH -p standard
#SBATCH --output=logs/BH_positions_%j.out
#SBATCH --error=logs/BH_positions_%j.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=FAIL

# --- Change these here! --- #
# Directory holding the runs: absolute, or relative to /standard/torrey-group/jkho/LtU_Accretion
BASEDIR="Constrained/Repositioning"
# Runs that differ only in RANDOM_REALIZATION; the first is the reference
BASE="modFF_AGN_lowstellar_strict_Repo"
RUNS="$BASE ${BASE}_Ran1 ${BASE}_Ran2 ${BASE}_Ran3 ${BASE}_Ran4 ${BASE}_Ran5"
# Map redshifts (nearest shared snapshot). Leave empty to space 4 maps from the first
# snapshot where every run has a BH to the last snapshot all runs share (z = 9 here)
ZMAPS=""
# Add --replot to EXTRA to remake the figure from the cache in output/ without reading the
# snapshots, e.g. after changing the plot style. --half-width 3 fixes the map size in kpc.
EXTRA=""

# Slurm copies this script when the job is submitted, so these can be changed and
# the script resubmitted while earlier jobs are still queued or running

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

$PYTHON plot_BH_position_stochasticity.py --basedir "$BASEDIR" --runs $RUNS ${ZMAPS:+--zmaps $ZMAPS} $EXTRA
