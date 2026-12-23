#!/bin/bash
# Train one RF-DETR variant on a Slurm cluster.
#
# Usage: sbatch --job-name=rfdetr_large slurm/train_rfdetr.slurm large 0
#        (arguments: <nano|small|medium|large> <seed>)
#
# Adapt the account, partition and the environment activation below to your cluster.
# On one NVIDIA A100 (10-GB MIG slice) the 300 epochs take about 20-40 hours.

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=47:59:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
mkdir -p logs
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname), start $(date), args: $@"

# Activate your environment, for example:
# source ~/miniconda3/bin/activate fhb
# Set the paths of the data and the output, for example:
# export FHB_DATA=~/fhb/Find-spikelet-and-wheat-spikelet
# export FHB_MODELS=~/fhb/models

python train_rfdetr.py "$@"
echo "end $(date)"
