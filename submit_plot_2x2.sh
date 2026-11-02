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

# Usage: sbatch submit_plot_2x2.sh [boxes...]
#   e.g. sbatch submit_plot_2x2.sh Constrained Zooms
#        sbatch submit_plot_2x2.sh small
# With no arguments, all three boxes are plotted.

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

BOXES=("$@")
if [ ${#BOXES[@]} -eq 0 ]; then
    BOXES=(all)
fi

$PYTHON plot_2x2_growth.py "${BOXES[@]}"
