#!/bin/bash
#SBATCH --job-name=expA_N10000_d784
#SBATCH --account=jakar_general
#SBATCH --partition=medium
#SBATCH --qos=jakar_medium_general
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --output=slurm_%x_%j.out
#SBATCH --error=slurm_%x_%j.err

# Raw 784-pixel MNIST (Q-FLAIR's "MNIST 28x28" dataset, Table I), N=10000.
# Time cap raised to 8h vs. the earlier PCA-10 run's 4h: d=784 means the
# classical feature-selection search (now via scipy bounded 1D minimize,
# not brute grid search) runs 78x more candidate features per iteration
# than the PCA-10 setup did, and real MNIST's iteration count is unknown
# ahead of time. Job still exits as soon as it finishes -- this is a
# safety ceiling, not an expected runtime.

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ~/work/conda_envs/quid_env

cd ~/work/Nowmi/SaTQML/experiments/expA_raw784/expA_N10000

echo "Job started: $(date)"
echo "Running on: $(hostname)"
echo "Python: $(which python)"
echo "----------------------------------------"

python run_experiment.py

echo "----------------------------------------"
echo "Job finished: $(date)"
