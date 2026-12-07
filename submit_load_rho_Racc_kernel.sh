#!/bin/bash
#SBATCH -J load_rho_Racc_kernel
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
##SBATCH --mem=64000
#SBATCH --time=06:00:00
#SBATCH -p interactive # standard
#SBATCH --output=logs/load_rho_Racc_kernel_%j.out
#SBATCH --error=logs/load_rho_Racc_kernel_%j.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# Reads the snapshots into output/Temps/{basedir}_rho_Racc_kernel.hdf5, which
# plot_rho_Racc_kernel.py (submit_rho_Racc_kernel.sh) and plot_Racc_gas_budget.py
# (submit_Racc_gas_budget.sh) plot from

# --- Change this here! --- #
# Directories holding the 12 runs ({Bondi,FF,modFF}_{AGN,noAGN}_{stellar,lowstellar}_strict*),
# absolute or relative to /project/torrey-group/jkho/LtU_accretion. One file per directory.
BASEPATHS="Constrained/Repositioning_NoSF" # " Zooms/Repositioning_NoSF Small_Uniform/Repositioning_NoSF"

# Slurm copies this script when the job is submitted, so BASEPATHS can be changed and
# the script resubmitted while earlier jobs are still queued or running

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

$PYTHON load_rho_Racc_kernel.py $BASEPATHS
