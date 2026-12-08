#!/bin/bash
#SBATCH -J BH_environment
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32000
#SBATCH --time=01:00:00
#SBATCH -p standard
#SBATCH --output=logs/BH_environment_%j.out
#SBATCH --error=logs/BH_environment_%j.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=FAIL

# Reads the BH and its surroundings into output/BH_environment/ with load_BH_environment.py
# (skipped if that file exists; set OVERWRITE=1 to read it again, e.g. after changing HALF_WIDTH
# or CENTER), then images them with plot_BH_environment.py into
# Plots/Referee_plots/BH_environment/. The numbers shown next to the image, and a table of the
# host FoF group's subhalos, are printed to the .out log.

# --- Change these here! --- #
# Run directory: absolute, or relative to /standard/torrey-group/jkho/LtU_Accretion or
# /project/torrey-group/jkho/LtU_accretion (tried in that order). Set up for the lenient ff run of
# the Constrained IC (the _correctd run extract_lenient_data.py uses), whose BH's host subhalo
# has no stellar mass at z = 10
RUN="Constrained/lenient/FF_constrained_AGN_stellar_lenient_correctd"
Z=10            # Redshift (the nearest snapshot, within 0.5)
BH_ID=""        # ParticleIDs of the BH to show; empty = the most massive BH
HALF_WIDTH=""   # Half-width of the region [physical kpc]; empty = 1.5 R_200 of the BH's FoF group
CENTER="BH"     # Centre the region on the BH, its host "subhalo" or its host "group"
OVERWRITE=0     # 1: read the run again even if its data file exists

# Slurm copies this script when the job is submitted, so these can be changed and
# the script resubmitted while earlier jobs are still queued or running

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

ARGS=(--run "$RUN" --z "$Z")
if [ -n "$BH_ID" ]; then
    ARGS+=(--bh-id "$BH_ID")
fi

LOAD_ARGS=(--center "$CENTER")
if [ -n "$HALF_WIDTH" ]; then
    LOAD_ARGS+=(--half-width "$HALF_WIDTH")
fi
if [ "$OVERWRITE" -eq 1 ]; then
    LOAD_ARGS+=(--overwrite)
fi

$PYTHON load_BH_environment.py "${ARGS[@]}" "${LOAD_ARGS[@]}" && $PYTHON plot_BH_environment.py "${ARGS[@]}"
