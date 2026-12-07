#!/bin/bash
#SBATCH -J Racc_gas_budget
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
##SBATCH --mem=4000
#SBATCH --time=00:30:00
#SBATCH -p interactive # standard
#SBATCH --output=logs/Racc_gas_budget_%j.out
#SBATCH --error=logs/Racc_gas_budget_%j.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=FAIL

# Only plots the data saved in output/Temps/ by submit_load_rho_Racc_kernel.sh, so run that
# first for the same BASEPATHS

# --- Change this here! --- #
# Directories holding the 12 runs ({Bondi,FF,modFF}_{AGN,noAGN}_{stellar,lowstellar}_strict*),
# absolute or relative to /project/torrey-group/jkho/LtU_accretion. One figure per directory;
# the box (seed mass, labels) is read from the first part of the path.
BASEPATHS="Constrained/Repositioning_NoSF" # " Zooms/Repositioning_NoSF Small_Uniform/Repositioning_NoSF"

# Slurm copies this script when the job is submitted, so BASEPATHS can be changed and
# the script resubmitted while earlier jobs are still queued or running

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

# Gas mass, stellar mass, SFR and net gas inflow inside R_acc, one line per feedback setting,
# each the mean of the ff and modff runs
$PYTHON plot_Racc_gas_budget.py $BASEPATHS
