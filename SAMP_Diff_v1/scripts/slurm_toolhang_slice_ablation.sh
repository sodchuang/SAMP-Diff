#!/usr/bin/env bash
# Submit from SAMP_Diff_v1; sbatch --account=YOUR_ACCOUNT this_script
#SBATCH --job-name=toolhang_slices
#SBATCH --partition=h200q
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=170G
#SBATCH --time=2-00:00:00
#SBATCH --output=toolhang_slices-%j.out
#SBATCH --error=toolhang_slices-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from SAMP_Diff_v1}"
PYTHON="${SAMP_PYTHON:-$HOME/.conda/envs/samp-robodiff310/bin/python}"
test -x "$PYTHON" || { echo '[ERROR] Set SAMP_PYTHON to the correct environment Python'; exit 1; }
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export TRAIN_ONLY="${TRAIN_ONLY:-0}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"

DATASET="${DATASET:-$PWD/data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5}"
RUN_NAME="${RUN_NAME:-toolhang_event_mix90_10_seed42_v2}"
SLICE_VARIANT="${SLICE_VARIANT:-mixed}"
BALANCE_FRACTION="${BALANCE_FRACTION:-0.10}"
MANIFEST="${MANIFEST:-$PWD/data/phase_labels/${RUN_NAME}.json}"
OUTPUT="$PWD/data/outputs/slice_ablation/$RUN_NAME"
test -f "$DATASET" || { echo "[ERROR] dataset not found: $DATASET"; exit 1; }
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9_.-]+$ ]] || { echo '[ERROR] invalid RUN_NAME'; exit 1; }
mkdir -p "$PWD/data/outputs/slice_ablation/.locks"
exec 9>"$PWD/data/outputs/slice_ablation/.locks/${RUN_NAME}.lock"
flock -n 9 || { echo "[ERROR] $RUN_NAME already has an active job"; exit 1; }
if [[ "$SLICE_VARIANT" == insert_xyz_reset && -e "$OUTPUT" ]]; then
  echo "[ERROR] V5 requires a fresh RUN_NAME; refusing to resume or overwrite $OUTPUT"
  exit 1
fi

# Fail before loading the full replay buffer if simulator/GPU support is absent.
"$PYTHON" - <<'PY'
import os, torch
if os.environ.get('TRAIN_ONLY') != '1':
    import robosuite
    from robosuite.environments.base import REGISTERED_ENVS
    assert 'ToolHang' in REGISTERED_ENVS, 'ToolHang is not registered in this environment'
x = torch.randn(2, 10, 16, device='cuda', requires_grad=True)
torch.fft.fft(x, dim=-1).abs().mean().backward()
torch.cuda.synchronize()
print('[ENV]', torch.__version__, torch.cuda.get_device_name(0), 'train_only=', os.environ.get('TRAIN_ONLY'))
PY

if [[ ! -f "$MANIFEST" ]]; then
  [[ "${ALLOW_WEAK_SLICES:-0}" == 1 ]] || {
    echo '[ERROR] Supply MANIFEST with validated phase labels, or explicitly set ALLOW_WEAK_SLICES=1.'; exit 1;
  }
  "$PYTHON" scripts/prepare_action_slices.py --dataset "$DATASET" --output "$MANIFEST" \
    --weak-event-labels --stored-actions-absolute
fi

ARGS=(--dataset "$DATASET" --manifest "$MANIFEST" --output "$OUTPUT"
      --variant "$SLICE_VARIANT" --balance-fraction "$BALANCE_FRACTION"
      --stored-actions-absolute --epochs 5000 --seed 42
      --batch-size 64 --n-envs 4 --rollout-every 50 --checkpoint-every 50 --device cuda:0)
if [[ -n "${BASELINE_CONFIG:-}" ]]; then ARGS+=(--baseline-config "$BASELINE_CONFIG"); fi
if [[ "$TRAIN_ONLY" == 1 ]]; then ARGS+=(--train-only); fi
if [[ "$SLICE_VARIANT" == insert_xyz_reset ]]; then ARGS+=(--n-test-vis "${N_TEST_VIS:-0}"); fi
if [[ -f "$OUTPUT/checkpoints/latest.ckpt" ]]; then ARGS+=(--resume); fi
echo "[RUN] $RUN_NAME"
echo "[OUTPUT] $OUTPUT"
echo "[VARIANT] $SLICE_VARIANT supplement=$BALANCE_FRACTION"
exec "$PYTHON" -u scripts/train_toolhang_slice_ablation.py "${ARGS[@]}"
