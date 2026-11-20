#!/bin/bash
#SBATCH -J w10cpu
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 120G
#SBATCH -o results/slurm_%j.out
# usage: sbatch ubai/stage_cpu.sbatch <stage> [workers] [extra args]
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w10
cd ~/ailab_w10
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
STAGE=$1; WORKERS=${2:-60}; shift; shift
python -W ignore scripts/run_stage.py $STAGE --workers $WORKERS "$@" > results/${STAGE}_${SLURM_JOB_ID}.out 2>&1
