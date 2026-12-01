#!/bin/bash
#SBATCH -J BH_positions
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4000
#SBATCH --time=00:20:00
#SBATCH -p standard
#SBATCH --output=logs/BH_positions_%j.out
#SBATCH --error=logs/BH_positions_%j.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=FAIL

# Only plots the data saved in output/ by submit_load_BH_position_stochasticity.sh, so run
# that first for the same families

# --- Change these here! --- #
# Families to plot, each named by its base run (see submit_load_BH_position_stochasticity.sh)
FAMILIES="FF_constrained_noAGN_fewseeds_stellar_correctd Bondi_constrained_AGN_stellar_SM5_LW300"

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

$PYTHON plot_BH_position_stochasticity.py --families $FAMILIES
