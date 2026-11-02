#!/bin/bash
#SBATCH -J plot_2x2
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8000
#SBATCH --time=00:30:00
#SBATCH -p standard
#SBATCH --output=logs/plot_2x2.out
#SBATCH --error=logs/plot_2x2.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=FAIL

# --- Change this here! --- #
# Boxes to plot: Constrained, Zooms, Low_mass_seeds (or small), or all
BOXES="Constrained Zooms Low_mass_seeds"

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

$PYTHON plot_2x2_growth.py $BOXES
