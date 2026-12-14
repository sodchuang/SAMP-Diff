#!/usr/bin/env bash
#SBATCH --job-name=toolhang_insert_focus
#SBATCH --partition=h200q
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=170G
#SBATCH --time=2-00:00:00
#SBATCH --output=toolhang_insert_focus-%j.out
#SBATCH --error=toolhang_insert_focus-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from SAMP_Diff_v1}"
export SAMP_PYTHON="${SAMP_PYTHON:-$HOME/.conda/envs/samp-robodiff310/bin/python}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
if [[ "${INSERT_XYZ_RESET:-0}" == 1 ]]; then
  export SLICE_VARIANT=insert_xyz_reset
  export N_TEST_VIS="${N_TEST_VIS:-0}"
  export RUN_NAME="toolhang_xyz_v5_seed42_${SLURM_JOB_ID:?}"
  unset BASELINE_CONFIG
else
  export SLICE_VARIANT=insert_focus
  export RUN_NAME="${RUN_NAME:-toolhang_native_insert_focus_seed42_v3_trainonly}"
fi
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9_.-]+$ ]] || { echo '[ERROR] invalid RUN_NAME'; exit 1; }
export DATASET="${DATASET:-$PWD/data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5}"
export MANIFEST="${MANIFEST:-$PWD/data/insertion_windows/toolhang_native_insert_windows_v1.json}"
export TRAIN_ONLY="${TRAIN_ONLY:-1}"
export BALANCE_FRACTION="${BALANCE_FRACTION:-0.10}"
export ALLOW_WEAK_SLICES=0
test -x "$SAMP_PYTHON" && test -f "$DATASET"
mkdir -p "$PWD/data/insertion_windows/.locks"
exec 8>"$PWD/data/insertion_windows/.locks/${RUN_NAME}.lock"
flock -n 8 || { echo '[ERROR] another job is preparing these windows'; exit 1; }
if [[ ! -f "$MANIFEST" ]]; then
  if [[ "$TRAIN_ONLY" == 1 || "$SLICE_VARIANT" == insert_xyz_reset ]]; then
    echo '[ERROR] This run requires the native insertion manifest prepared on the LAB machine.'
    echo "Upload it to: $MANIFEST (no dataset reconversion required)"
    exit 1
  fi
  "$SAMP_PYTHON" -u scripts/prepare_toolhang_insertion_windows.py \
    --dataset "$DATASET" --output "$MANIFEST" --stored-actions-absolute
fi
exec 8>&-
if [[ "${PREPARE_ONLY:-0}" == 1 ]]; then
  echo "[AUDIT ONLY] inspect $MANIFEST and ${MANIFEST}.audit.json; no training started"
  exit 0
fi
exec bash scripts/slurm_toolhang_slice_ablation.sh
