# ToolHang insertion-focus pilot (no trained improvement claim)

## Opt-in V5: XYZ history reset vs the V3 sampling control

The sampling-only discussion below describes V3. V5 changes **only the XYZ
source rule** relative to the same native insert_focus run. Use matching
sampling fraction (default 0.10), train/eval mode, seed and epoch budget.
V5 is not a fix to scoring and has no demonstrated success-rate gain yet.

From SAMP_Diff_v1, after preparing the same verified manifest described below:

```bash
export INSERT_XYZ_RESET=1 TRAIN_ONLY=1 PREPARE_ONLY=0 BALANCE_FRACTION=0.10
export MANIFEST="$PWD/data/insertion_windows/toolhang_native_insert_windows_v1.json"
sbatch --account=ChingWenMa scripts/slurm_toolhang_insert_focus.sh
```

Slurm creates a fresh toolhang_xyz_v5_seed42_JOBID output. It refuses an existing
directory. TRAIN_ONLY=0 enables the original 50-episode rollout every 50 epochs
on a simulator-capable host; V5 defaults to N_TEST_VIS=0. For V3 unset
INSERT_XYZ_RESET and give a fresh RUN_NAME before submitting. Update the lab
checkout too: V5 checkpoints include a required, non-trainable gate buffer.

For a CPU config preview use scripts/train_toolhang_slice_ablation.py with
--variant insert_xyz_reset --stored-actions-absolute --train-only --dry-run
and --dataset, --manifest, --output (new scratch path, not the training output).
Full manifest digest verification still happens when the dataset is instantiated.

Calibration uses training demos only, up to 48 frames **before** each verified
anchor. For raw EEF XYZ and absolute finger separation the box uses the
2.5th/97.5th percentiles with 10 mm XYZ and 3 mm width margins. This is a
pilot proxy, not a measured frame-to-hole transform. The same rule uses only
the last available observation at each decision, never the future event label.
The first chunk remains cold. On later hits, only XYZ starts from standard
Gaussian DCT coefficients. The new prediction still updates the history buffer.
Outside the box normal history resumes; rotation, gripper and RNG draws are
unchanged for identical inputs. No success predicate or action clamp changed.

Inspect sampling_protocol.json → xyz_gate.frame_audit. Compare approach hits
with early and later hits: high later rates suggest confusing hanging with
insertion. These are training-frame diagnostics, not rollout rates. Check
test/insert_xyz_reset_chunks_SEED in lab eval_log.json for actual overrides.
Compare Insert and Full at matched epochs with identical environment seeds,
policy seed and n_envs. Keep the same evaluation mode for both training arms.

## Confirmed evidence vs hypotheses

The user's50-episode results report baseline epoch1750: grasp/lift100%,
insert48%,full22%; mixed epoch3700: grasp/lift100%,insert2%,full0%. Jerk and
boundary MSE are lower for the latter. These are different checkpoints with
incomplete policy-RNG/build provenance; they do NOT isolate the causal effect of
sampling. The original school baseline code was never pushed: no GitHub commit
or historical branch is claimed to reproduce that checkpoint's source exactly.
Existing baseline experiments/configurations and success predicates are untouched.

Code inspection confirms:

1. The old event labeler calls a fixed12-step interval before gripper opening
   `align`. It does NOT measure frame-to-stand alignment or assembly. The10%
   balanced supplement therefore has no verified correspondence to insertion.
2. The mixed sampler retains the epoch window count, original90% subset and
   real episode-local chunks, but its supplement distributes mass among weak
   phase labels, not specifically successful insertion approach windows.
3. Current ToolHang uses horizon16,obs2,execution8,zero latency and aligned group
   history shift8. The OA convention executes `[To-1:To-1+8]`. No confirmed
   arithmetic offset bug was found in this configuration. Training uses aligned
   teacher-forced history with a held tail, not an actual predicted prior;
   that train/inference gap remains a hypothesis, not changed in this pilot.
4. SequenceSampler repeats episode endpoints for padding and does not cross
   episodes. The new supplement rejects windows whose EXECUTED range is padded;
   original sampling and original chunk contents are preserved.
5. The existing normalizer computes replay-buffer statistics across loaded
   episodes, including held-out validation episodes. `normalizer_use_full_dataset`
   is not a train-only statistics switch. This is a shared baseline limitation,
   not demonstrated to explain the sampling difference; it is not silently
   changed in only one comparison arm.

We cannot identify XYZ, rotation noise, or history as the dominant causal source
from a single128px video. The selected fix changes only supplement selection,
not model architecture, parameter noise, group loss weights, action steps, latch,
success thresholds, or history handling. It is not a phase-routing system.

## New data preparation

`prepare_toolhang_insertion_windows.py` restores each recorded simulator state
WITHOUT loading incompatible old XML. It verifies all recorded low-dim observation
vectors against the restored state and reads the existing native
`_check_frame_assembled()` predicate. The first10 consecutive true states anchor
the event (matching the current eval insertion hold default). The window starts
96 control steps earlier and ends16 steps after confirmation. These are explicit
pilot window lengths, NOT validated optimal semantic boundaries or global time8s.

The first3 demos additionally receive sampled ONE-STEP action replay checks
around approach/insertion. Defaults reject observation differences above1e-4,
EEF position error above1cm, rotation error above0.1rad, or event coverage below90%.
These audit tolerances do NOT change environment success. They are preliminary
compatibility gates, not a full trajectory replay guarantee. Failed audits write
`.audit.json` but DO NOT create an accepted manifest or start training.

Manifest hashes bind each demo's states,actions,and low-dimensional observations.
Offline future event labels select training samples only; eval never receives
ground-truth phase/assembly state. No HDF5 actions or metadata are rewritten.

## Training semantics

`InsertionFocusedDataset` delegates unmodified actions, observations, normalizer
and validation windows to the original loader. Each epoch samples90% of original
windows uniformly without replacement and10% only from eligible insertion windows
with replacement, then shuffles. Epoch length and optimizer update count remain
unchanged. The ENTIRE ToolHang demonstration remains available, including tool
pickup and hanging; this is not an insert-only cropped dataset.

Eligible execution ranges must fit inside both the event window and real episode
frames. The sampler uses only the training split. A private seed+epoch generator
preserves its sampling rule on resume. `sampling_audit/sampling_audit.json` records
original/expected/actual focus mass,counts,unique windows,and representative index
mappings. Up to6 raw continuous chunks are exported as NPZ for inspection. The
10% is a supplemental draw fraction, not a guarantee of10% total insertion data.

## H200 workflow

### Train-only school / simulation on laboratory machine

The insertion-focus Slurm launcher now defaults to `TRAIN_ONLY=1`. It NEVER
constructs MuJoCo workers, runs task eval, or records videos at school. It requires
a native insertion JSON prepared using the LAB machine's known dataset/env.
Only that small JSON must be copied; the same existing HDF5 stays on each machine.
The manifest's per-demo digests reject nonmatching copies.

On the laboratory Linux machine, from SAMP_Diff_v1:

```bash
python -u scripts/prepare_toolhang_insertion_windows.py \
  --dataset data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5 \
  --output data/insertion_windows/toolhang_native_insert_windows_v1.json \
  --stored-actions-absolute
```

This is OFFLINE data preparation/one-step replay, not model eval or training.
If it passes, upload `toolhang_native_insert_windows_v1.json` into the school's
`SAMP_Diff_v1/data/insertion_windows/`. Then submit at school:

```bash
export TRAIN_ONLY=1
export PREPARE_ONLY=0
export RUN_NAME=toolhang_native_insert_focus_seed42_v3_trainonly
export MANIFEST="$PWD/data/insertion_windows/toolhang_native_insert_windows_v1.json"
sbatch --account=ChingWenMa scripts/slurm_toolhang_insert_focus.sh
```

Other SAMP_PYTHON/DATASET settings below still apply. Training saves checkpoints
every50; no insert/full scores or videos are generated. Score=0 components in
legacy checkpoint filenames are placeholders in train-only mode, NOT evaluated
failure rates. A missing-test-score top-k warning is likewise not an eval result.
Download fixed epoch checkpoints and run eval.py on the lab machine with the
local --dataset-path and a fixed --policy-seed. No follow-up eval job is submitted.
Use a new run name: resuming an eval-enabled run as train-only is rejected.

### Optional school-side audit/eval mode (not the user's default workflow)

The previous two-step audit/eval-enabled workflow remains opt-in: set
`TRAIN_ONLY=0` explicitly for ALL commands below. Do not use it when the school
cluster is intended for training only.

In the correct school checkout and compatible environment:

```bash
cd ~/SAMP-Diff-github
git pull --ff-only
cd SAMP_Diff_v1
export SAMP_PYTHON="$HOME/.conda/envs/samp-robodiff310/bin/python"
export DATASET="$PWD/data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5"
export RUN_NAME=toolhang_native_insert_focus_seed42_v3
export PREPARE_ONLY=1
export TRAIN_ONLY=0
sbatch --account=ChingWenMa scripts/slurm_toolhang_insert_focus.sh
```

First inspect `data/insertion_windows/${RUN_NAME}.json.audit.json` and successful
event indices/traces. This submission does preparation only, no training. Once
that audit passes and you approve its windows:

```bash
export PREPARE_ONLY=0
sbatch --account=ChingWenMa scripts/slurm_toolhang_insert_focus.sh
```

The same script then starts a NEW5000-epoch full-task run with fixed group HG,
batch64,seed42,6 flow steps,eval/checkpoint every50,50test episodes and4videos.
Original baseline flags are the same as the existing launcher; exact school
baseline matching still requires its saved config via BASELINE_CONFIG. Use a new
run name, not the old degraded mixed checkpoint. A stopped run resumes only with
a valid latest checkpoint and unchanged protocol. No automatic Slurm resubmission.
Artifacts remain under data/outputs/slice_ablation/$RUN_NAME; check disk quota.

For a direct command use train_toolhang_slice_ablation.py with
`--variant insert_focus --balance-fraction .1 --manifest VERIFIED.json` and the
usual dataset/output/seed flags. Weak or failed manifests are rejected.

## Comparable evaluation

eval.py now accepts optional `--policy-seed 42`, separately from the environment
`--test-start-seed 100000`. It records checkpoint absolute path,SHA256,size and
policy seed in eval_log.json and saves eval_config.yaml. Default policy seed stays
None for compatibility. Re-evaluate matched checkpoints with identical versions,
n_envs,horizons,episodes/seeds,EMA choice and policy seed before causal claims.
Do not select a model based solely on smoothness or change task success rules.

## Verification limits

CPU tests use synthetic HDF5, the real SequenceSampler method bodies and real
PyTorch DataLoader. They check event stability, nontruncated approach context,
execution offsets, padding/episode boundaries, split isolation, unchanged chunks
and normalizer delegation, sampled mass, resume RNG, audit failure gates and
source digest validation. Mock simulation tests validate audit logic ONLY.
No real ToolHang training or formal rollout evaluation was run in this Windows
workspace. The three user-provided state checks are not our action replay test.
No insert/full success improvement or0.8 result is claimed.
