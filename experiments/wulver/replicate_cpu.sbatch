#!/bin/bash -l
#SBATCH --job-name=replicate_cpu
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4000M
#SBATCH --time=12:00:00
#SBATCH --array=0-2
#SBATCH --output=experiments/wulver/logs/%x_%A_%a.out

# Replication anchor (component C) for the CPU models (XGBoost, logistic
# regression): the full training window, one array task per seed (0-2).
#   experiments/wulver/submit.sh --job-name=replicate_xgboost experiments/wulver/replicate_cpu.sbatch xgboost

set -euo pipefail
MODEL=${1:?usage: submit.sh experiments/wulver/replicate_cpu.sbatch <model>}
SEED=$SLURM_ARRAY_TASK_ID

echo "model=$MODEL n_train=full seed=$SEED host=$(hostname) started: $(date)"
# #!/bin/bash -l reads ~/.bash_profile, and a cd there would move the job out of the repo.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python -m leadrank.run --model "$MODEL" --n-train full --seed "$SEED" \
    --out "experiments/results/$MODEL/full_s${SEED}.json"
echo "finished: $(date)"
