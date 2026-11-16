#!/bin/bash
#SBATCH -J compare_sims
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32000
#SBATCH --time=01:00:00
#SBATCH -p standard
#SBATCH --output=logs/compare_sims.out
#SBATCH --error=logs/compare_sims.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=FAIL

# The simulations and redshift to compare are set at the top of plot_compare_sims.py

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

$PYTHON plot_compare_sims.py
