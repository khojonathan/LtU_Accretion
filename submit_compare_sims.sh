#!/bin/bash
#SBATCH -J compare_sims
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32000
#SBATCH --time=01:00:00
#SBATCH -p standard
#SBATCH --output=logs/compare_sims_%j.out
#SBATCH --error=logs/compare_sims_%j.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=ALL

# Reads the two sims into output/Comparing_sims/ with load_compare_sims.py (skipped if that
# comparison was already read; set OVERWRITE=1 to read it again), then plots it with
# plot_compare_sims.py

# --- Change these here! --- #
# Directory holding both sims: absolute, or relative to /project/torrey-group/jkho/LtU_accretion
# e.g. Constrained/Repositioning, Zooms/Repositioning_NoSF, Small_Uniform/Repositioning_NoSF
BASEDIR="Constrained/Repositioning"
SIM1="Bondi_AGN_stellar_strict_Repo"    # Sim directories inside BASEDIR (add _NoSF for the NoSF runs)
SIM2="Bondi_AGN_lowstellar_strict_Repo"
Z=10 # Redshift of the comparison
OVERWRITE=0 # 1: read the sims again even if this comparison's data file exists

# Slurm copies this script when the job is submitted, so these can be changed and
# the script resubmitted while earlier jobs are still queued or running

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

ARGS=(--basedir "$BASEDIR" --sim1 "$SIM1" --sim2 "$SIM2" --z "$Z")

EXTRA=""
if [ "$OVERWRITE" -eq 1 ]; then
    EXTRA="--overwrite"
fi

$PYTHON load_compare_sims.py "${ARGS[@]}" $EXTRA && $PYTHON plot_compare_sims.py "${ARGS[@]}"
