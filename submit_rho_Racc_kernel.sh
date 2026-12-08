#!/bin/bash
#SBATCH -J rho_Racc_kernel
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
##SBATCH --mem=4000
#SBATCH --time=00:30:00
#SBATCH -p interactive # standard
#SBATCH --output=logs/rho_Racc_kernel_%j.out
#SBATCH --error=logs/rho_Racc_kernel_%j.err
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

# Left: density inside the BH kernel in the Bondi runs; middle: gas temperature inside the BH
# kernel in the Bondi runs; right: density inside the accretion radius in the ff and modff runs.
# Two versions: *_rho_Racc_kernel.png averages the log over the runs sharing one feedback setting
# (AGN, No AGN, Full Stellar, Low Stellar); *_rho_Racc_kernel_per_variation.png has one line per
# feedback variation, averaging only over ff and modff in the right panel
$PYTHON plot_rho_Racc_kernel.py $BASEPATHS
