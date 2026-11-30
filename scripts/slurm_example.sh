#!/bin/bash
# Example batch script for a Slurm cluster. Adjust partition, account and time to your system.
#SBATCH --job-name=gembench
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --time=2-00:00:00
#SBATCH --output=gembench-%j.out
#SBATCH --error=gembench-%j.err
cd "$SLURM_SUBMIT_DIR"
# source your Python environment here, e.g.  source .venv/bin/activate
bash scripts/run_benchmark.sh data/datasets "$SLURM_NTASKS"
