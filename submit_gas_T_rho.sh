#!/bin/bash
#SBATCH -J gas_T_rho
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4000
#SBATCH --time=00:20:00
#SBATCH -p standard
#SBATCH --output=logs/gas_T_rho_%j.out
#SBATCH --error=logs/gas_T_rho_%j.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=END,FAIL

# Only plots the data saved in output/Temps/ by submit_load_gas_T_rho.sh, so run that
# first for the same directories

# --- Change these here! --- #
# Directories holding the 12 runs ({Bondi,FF,modFF}_{AGN,noAGN}_{stellar,lowstellar}_*) of each IC,
# absolute or relative to /project/torrey-group/jkho/LtU_accretion
LARGE="Constrained/Repositioning_NoSF"    # Large Halo IC column
MEDIUM="Zooms/Repositioning_NoSF"         # Medium Halo IC column
SMALL="Small_Uniform/Repositioning_NoSF"  # Small Halo IC column

# Slurm copies this script when the job is submitted, so these can be changed and
# the script resubmitted while earlier jobs are still queued or running

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

$PYTHON plot_gas_T_rho.py --large "$LARGE" --medium "$MEDIUM" --small "$SMALL"
