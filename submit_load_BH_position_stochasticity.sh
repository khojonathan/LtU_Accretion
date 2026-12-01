#!/bin/bash
#SBATCH -J load_BH_positions
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32000
#SBATCH --time=02:00:00
#SBATCH -p standard
#SBATCH --output=logs/load_BH_positions_%j.out
#SBATCH --error=logs/load_BH_positions_%j.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=FAIL

# Reads the snapshots into output/BH_position_stochasticity_{family}.pkl, which
# plot_BH_position_stochasticity.py (submit_BH_position_stochasticity.sh) plots from

# --- Change these here! --- #
# Directory holding the runs: absolute, or relative to /standard/torrey-group/jkho/LtU_Accretion
BASEDIR="Constrained/old"
# One figure per family: the base run, whose _random* copies differ only in RANDOM_REALIZATION.
# All use dynamical friction (BH_DF_DISCRETE). The base run is the reference.
#   FF_constrained_noAGN_fewseeds_stellar_correctd: _random, _random2 (run on 250 MPI tasks, base on 256)
#   Bondi_constrained_AGN_stellar_SM5_LW300:        _random, _random2 (all on 256 MPI tasks)
#   FF_constrained_AGN_fewseeds_stellar_correctd:   _random only (250 vs 256 MPI tasks)
FAMILIES="FF_constrained_noAGN_fewseeds_stellar_correctd Bondi_constrained_AGN_stellar_SM5_LW300"
SUFFIXES="_random _random2"
# Map redshifts (nearest shared snapshot). Leave empty to space 4 maps from the first
# snapshot where every run has a BH to the last snapshot all runs share
ZMAPS=""
# --half-width 3 in EXTRA fixes the map size in kpc.
# --kernel-field SinkKernelRadius uses the free-fall accretion kernel for <h_BH> instead of BH_Hsml
# (only the FF runs have it; Bondi runs then show no <h_BH>).
EXTRA=""

# Slurm copies this script when the job is submitted, so these can be changed and
# the script resubmitted while earlier jobs are still queued or running

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

for BASE in $FAMILIES; do
    RUNS="$BASE"
    for SUF in $SUFFIXES; do
        # Skip suffixes this family doesn't have (e.g. no _random2 for the FF AGN runs)
        if [ -d "/standard/torrey-group/jkho/LtU_Accretion/$BASEDIR/$BASE$SUF" ] || [ -d "$BASEDIR/$BASE$SUF" ]; then
            RUNS="$RUNS $BASE$SUF"
        fi
    done
    echo "### $BASEDIR: $RUNS"
    $PYTHON load_BH_position_stochasticity.py --basedir "$BASEDIR" --runs $RUNS ${ZMAPS:+--zmaps $ZMAPS} $EXTRA
done
