#!/bin/bash -l
#SBATCH --job-name=sweep
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000M
#SBATCH --time=06:00:00
#SBATCH --array=0-11
#SBATCH --output=experiments/wulver/logs/%x_%A_%a.out

# Training-size sweep (component D) on one 10 GB GPU slice: one array task per
# (size, seed) pair for one model, 4 sizes x 3 seeds = 12 tasks. Tasks 0-2 are
# 500 rows (seeds 0-2), 3-5 are 2,000, 6-8 are 10,000 and 9-11 are 50,000.
# The account comes from submit.sh:
#   experiments/wulver/submit.sh --job-name=sweep_mlp experiments/wulver/sweep.sbatch mlp
# To rerun only failed tasks, put --array=<ids> (for example --array=4,7)
# before the script name.

set -euo pipefail
MODEL=${1:?usage: submit.sh experiments/wulver/sweep.sbatch <model>}
SIZES=(500 2000 10000 50000)
SEEDS=(0 1 2)
N_TRAIN=${SIZES[$((SLURM_ARRAY_TASK_ID / ${#SEEDS[@]}))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % ${#SEEDS[@]}))]}

echo "model=$MODEL n_train=$N_TRAIN seed=$SEED host=$(hostname) started: $(date)"
# #!/bin/bash -l reads ~/.bash_profile, and a cd there would move the job out of the repo.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python -m leadrank.run --model "$MODEL" --n-train "$N_TRAIN" --seed "$SEED" \
    --out "experiments/results/$MODEL/n${N_TRAIN}_s${SEED}.json"
echo "finished: $(date)"
