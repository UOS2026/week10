#!/bin/bash
#SBATCH -J w10stage
#SBATCH -p gpu1,gpu6,gpu2
#SBATCH -N 1
#SBATCH --gres gpu:1
#SBATCH -c 8
#SBATCH --mem 48G
#SBATCH -o results/slurm_%j.out
# usage: sbatch ubai/stage_gpu.sbatch <stage> [workers] [extra args, e.g. --only v1,v2]
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w10
cd ~/ailab_w10
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name --format=csv,noheader
STAGE=$1; WORKERS=${2:-8}; shift; shift
python -W ignore scripts/run_stage.py $STAGE --workers $WORKERS "$@" > results/${STAGE}_${SLURM_JOB_ID}.out 2>&1
