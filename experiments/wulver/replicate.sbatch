#!/bin/bash -l
#SBATCH --job-name=replicate
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000M
#SBATCH --time=1-00:00:00
#SBATCH --array=0-2
#SBATCH --output=experiments/wulver/logs/%x_%A_%a.out

# Replication anchor (component C) for the GPU models (MLP, FT-Transformer):
# the full training window, one array task per seed (0-2). Compare the test
# ROC AUC with TabReD's Table 3. CPU models use replicate_cpu.sbatch.
# The course QOS allows up to 3 days. The neural models stop 30 minutes before
# the limit and keep their best epoch, so a long run still writes its result.
#   experiments/wulver/submit.sh --job-name=replicate_mlp experiments/wulver/replicate.sbatch mlp

set -euo pipefail
MODEL=${1:?usage: submit.sh experiments/wulver/replicate.sbatch <model>}
SEED=$SLURM_ARRAY_TASK_ID

echo "model=$MODEL n_train=full seed=$SEED host=$(hostname) started: $(date)"
# #!/bin/bash -l reads ~/.bash_profile, and a cd there would move the job out of the repo.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python -m leadrank.run --model "$MODEL" --n-train full --seed "$SEED" \
    --out "experiments/results/$MODEL/full_s${SEED}.json"
echo "finished: $(date)"
