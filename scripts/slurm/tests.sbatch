#!/bin/bash
#SBATCH --job-name=toktalk-tests
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Full test suite including GPU tests (TokTalk + FLAME assets required).
#   sbatch [-A <account>] scripts/slurm/tests.sbatch
source scripts/slurm/common.sh

python -m pytest -v
