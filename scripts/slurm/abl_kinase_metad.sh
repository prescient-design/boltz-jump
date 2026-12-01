#!/bin/bash
#SBATCH --job-name=abl_metad
#SBATCH --output=logs/abl_metad_%A_%a.out
#SBATCH --error=logs/abl_metad_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --array=0-5
# Abl kinase walk-jump with well-tempered metadynamics on centroid versions of the
# DFG distances, from the active (6XR6) and inactive (6XR7) structures, at three
# hill heights. 1b numbering = construct position + 247:
#   D1': alphaC C-alphas 307-311 (around M309) - F401 ring centroid
#   D2': beta3 C-alphas 289-291 (around K290)  - F401 ring centroid
# (single-atom D1/D2 tore the Phe side chain off: the force on one atom is not
# undone by the denoiser). Submit with: scripts/slurm/submit.sh gpu scripts/slurm/abl_kinase_metad.sh
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f .env ] && { set -a; source .env; set +a; }
source .venv/bin/activate
OUT_DIR="${RESULTS_DIR}/abl_kinase_metad_centroid"
mkdir -p "$OUT_DIR"

STARTS=(6XR6 6XR7)
HEIGHTS=(0.5 2.0 8.0)
start=${STARTS[$((SLURM_ARRAY_TASK_ID / 3))]}
height=${HEIGHTS[$((SLURM_ARRAY_TASK_ID % 3))]}
boltz-jump predict "configs/abl_kinase/abl_kinase_from_${start}.yaml" --no_kernels --override \
    --out_dir "$OUT_DIR" --walk_jump_steps 2000 --seed 0 \
    --diversity_mode metad_dist --diversity_cv "60..64:CA-154:CG+CD1+CD2+CE1+CE2+CZ,42..44:CA-154:CG+CD1+CD2+CE1+CE2+CZ" \
    --diversity_height "$height" --diversity_width 1.0 --diversity_deposit_every 10 --diversity_bias_factor 10
