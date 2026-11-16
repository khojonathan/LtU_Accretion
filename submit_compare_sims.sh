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

# --- Change these here! --- #
# Box: Zooms, Constrained or Low_mass_seeds; Sim: any name in load_data_updated.py's Simpaths
BOX1="Constrained"
SIM1="modFF_AGN_stellar_strict_Repo"
BOX2="Constrained"
SIM2="modFF_AGN_lowstellar_strict_Repo"
Z=9 # Redshift of the comparison

# Slurm copies this script when the job is submitted, so these can be changed and
# the script resubmitted while earlier jobs are still queued or running

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

$PYTHON plot_compare_sims.py --box1 "$BOX1" --sim1 "$SIM1" --box2 "$BOX2" --sim2 "$SIM2" --z "$Z"
