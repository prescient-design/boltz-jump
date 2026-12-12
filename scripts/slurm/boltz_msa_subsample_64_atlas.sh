#!/bin/bash
#SBATCH --job-name=boltz_msa_subsample_64
#SBATCH --output=logs/boltz_msa_subsample_64_%A_%a.out
#SBATCH --error=logs/boltz_msa_subsample_64_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-39

# Create logs directory if it doesn't exist
mkdir -p logs

# Set up paths
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f .env ] && { set -a; source .env; set +a; }
source .venv/bin/activate

CONFIGS_DIR="configs/atlas_test_msa/configs"
OUT_DIR="${RESULTS_DIR}/atlas_test_msa${RUN_TAG:-}"

mkdir -p ${OUT_DIR}

# Get list of all config files
CONFIG_FILES=($(find "${CONFIGS_DIR}" -name "*.yaml" -type f | sort))

# Calculate total number of configs
TOTAL_CONFIGS=${#CONFIG_FILES[@]}

echo "Found ${TOTAL_CONFIGS} config files"

# Check if array index is within bounds
if [ ${SLURM_ARRAY_TASK_ID} -ge ${TOTAL_CONFIGS} ]; then
    echo "Array index ${SLURM_ARRAY_TASK_ID} exceeds number of configs (${TOTAL_CONFIGS})"
    exit 0
fi

# Get the config file for this array task (0-based)
CONFIG_FILE=${CONFIG_FILES[$SLURM_ARRAY_TASK_ID]}
CONFIG_BASENAME=$(basename "${CONFIG_FILE}" .yaml)

echo "Processing config ${SLURM_ARRAY_TASK_ID}/${TOTAL_CONFIGS}: ${CONFIG_FILE}"

# Run boltz predict for this specific config
CMD="boltz predict ${CONFIG_FILE} --no_kernels --override --out_dir ${OUT_DIR} --subsample_msa --num_subsampled_msa 64 --diffusion_samples 100 --max_parallel_samples 1"

# Run the command
# Optional: SEED=<int> makes the run reproducible; RUN_TAG=<suffix> writes to a separate results directory;
# METHOD=<name> sets Boltz-2's method conditioning (default x-ray diffraction; boltz-jump defaults to md).
[ -n "${SEED:-}" ] && CMD="${CMD} --seed ${SEED}"
[ -n "${METHOD:-}" ] && CMD="${CMD} --method ${METHOD}"
echo "Running command: ${CMD}"
if ${CMD}; then
    echo "Successfully processed ${CONFIG_BASENAME}"
else
    echo "Failed to process ${CONFIG_BASENAME}"
    exit 1
fi

echo "Completed processing ${CONFIG_BASENAME}"

