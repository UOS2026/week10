#!/bin/bash
#SBATCH -J w10nb
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem 32G
#SBATCH -o results/slurm_nb_%j.out
# usage: sbatch ubai/notebook_cpu.sbatch <notebook.ipynb in ~/ailab_w10> <executed name>
# Runs from ~/ailab_w10 (dataset/, results/ladder/) on one CPU thread, exactly like the sweeps,
# so the notebook reproduces the sweep's Validation numbers.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w10
cd ~/ailab_w10
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore
hostname; lscpu | grep "Model name"
jupyter nbconvert --to notebook --execute "$1" --output-dir final --output "$2" \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3
