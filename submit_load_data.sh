#!/bin/bash
#SBATCH -J load_data
#SBATCH -A torrey-group
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=7500
#SBATCH --time=1-00:00:00
#SBATCH -p standard
#SBATCH --output=logs/loading.out
#SBATCH --error=logs/loading.err
#SBATCH --mail-user=yja6qa@virginia.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# --- Change this here! --- #
# Directories holding the 12 strict runs ({Bondi,FF,modFF}_{AGN,noAGN}_{stellar,lowstellar}_strict*),
# absolute or relative to /project/torrey-group/jkho/LtU_accretion. Each gets output/{basedir}.hdf5,
# which plot_2x2_growth.py and plot_Mbh_Mstar.py (submit_plot_2x2.sh) plot from.
BASEPATHS="Constrained/Repositioning_NoSF Zooms/Repositioning_NoSF Small_Uniform/Repositioning_NoSF"
# 1: also read the strict and lenient seeding runs set in extract_lenient_data.py into
#    output/lenient_bh_growth_correctd_repo.hdf5 (the lenient lines of plot_Mbh_Mstar.py)
LENIENT=1

# Slurm copies this script when the job is submitted, so these can be changed and
# the script resubmitted while earlier jobs are still queued or running

# Call kho_env's Python directly: conda activate in batch jobs can leave the
# miniforge module's base Python ahead of the env on PATH
PYTHON=$HOME/.conda/envs/kho_env/bin/python

# One thread per worker; the loaders run SLURM_CPUS_PER_TASK worker processes
export OMP_NUM_THREADS=1

$PYTHON load_data_updated.py $BASEPATHS

if [ "$LENIENT" -eq 1 ]; then
    $PYTHON extract_lenient_data.py
fi
