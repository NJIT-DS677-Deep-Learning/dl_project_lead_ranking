#!/bin/bash -l
#SBATCH --job-name=claim_check
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000M
#SBATCH --time=01:00:00
#SBATCH --array=0-19
#SBATCH --output=experiments/wulver/logs/%x_%A_%a.out

# Follow-up claim test (issue #10) on one 10 GB GPU slice: TabPFN.
# 20 tasks: 0-9 are 500 quotes (seeds 0-9), 10-19 are 2,000 (seeds 0-9). Seeds
# 0-2 draw the same rows as the sweep. Results go to experiments/results_claimcheck/
# so experiments/results/ stays as the sweep left it.
#   experiments/wulver/submit.sh --job-name=cc_tabpfn experiments/wulver/claim_check.sbatch tabpfn
# To rerun only failed tasks, put --array=<ids> before the script name.

set -euo pipefail
MODEL=${1:?usage: submit.sh experiments/wulver/claim_check.sbatch <model>}
SIZES=(500 2000)
SEEDS=(0 1 2 3 4 5 6 7 8 9)
N_TRAIN=${SIZES[$((SLURM_ARRAY_TASK_ID / ${#SEEDS[@]}))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % ${#SEEDS[@]}))]}

echo "model=$MODEL n_train=$N_TRAIN seed=$SEED host=$(hostname) started: $(date)"
# #!/bin/bash -l reads ~/.bash_profile, and a cd there would move the job out of the repo.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python -m leadrank.run --model "$MODEL" --n-train "$N_TRAIN" --seed "$SEED" \
    --out "experiments/results_claimcheck/$MODEL/n${N_TRAIN}_s${SEED}.json"
echo "finished: $(date)"
