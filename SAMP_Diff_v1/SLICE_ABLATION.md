# ToolHang: sampling-only slice ablation

For the newer insertion-priority run, use [TOOLHANG_INSERTION_FIX.md](TOOLHANG_INSERTION_FIX.md).
It replaces the weak-label supplement with native-event-audited insertion windows.
The recipes below are retained as historical/controlled comparisons, not silently
converted into the new experiment.

## Recommended next pilot: 90/10 mixed sampling

The next recipe is `--variant mixed --balance-fraction 0.10`: each epoch takes
90% of its windows from a uniform subset WITHOUT replacement, then adds 10%
inverse-phase-count draws WITH replacement and shuffles their union. Counts are
rounded to integer windows; epoch length and optimizer update budget are unchanged.
This means original **window distribution**, not replaying entire demonstrations
as one training sample. Continuous action chunks, including stage boundaries,
are unchanged. The original 100% balanced recipe remains available explicitly
as `--variant balanced`; baseline has no supplemental sampler.

The 90/10 choice is an unvalidated conservative hypothesis, not a success-rate
guarantee. It still uses the same weak event labels unless reviewed annotations
are supplied. No new source profiles, boundary history rules, phase loss or
inference steps are enabled. Start a NEW experiment rather than inheriting the
degraded balanced model. Model, optimizer and EMA initialize as in baseline.

Slurm now defaults to this mixed recipe and a NEW run name:

```bash
export RUN_NAME=toolhang_event_mix90_10_seed42_v2
export SLICE_VARIANT=mixed
export BALANCE_FRACTION=0.10
export ALLOW_WEAK_SLICES=1
sbatch --account=ChingWenMa scripts/slurm_toolhang_slice_ablation.sh
```

Set DATASET and SAMP_PYTHON as below. Use the same RUN_NAME and ratio only when
resuming this new experiment; changing the saved mixture ratio is rejected.
A run lock prevents two active Slurm jobs from writing the same output. To resume
an OLD fully balanced run explicitly set `SLICE_VARIANT=balanced` and its old
RUN_NAME; do not use that model as the new mixed run's starting checkpoint.

This is a separate experiment from `train_fixed_phase_task.py`. That earlier
launcher trains phase-dependent source profiles and requires an online phase
provider for deployment. Do not use it to claim an isolated slicing effect.

Here baseline vs balanced vs mixed differs only in training-window sampling. One fixed
SAMP policy, its group spectral constants, aligned history, action horizon,
execution chunk and inference steps stay unchanged. Phase IDs are NOT consumed
by the policy and are NOT supplied at eval. Validation uses its original windows.

`SlicedRobomimicDataset` assigns each existing window the phase at its current
action anchor. Full continuous chunks are retained, including transitions; no
window crosses demonstrations. A weighted sampler draws with replacement using
inverse phase counts (equal expected mass per observed phase), with EXACTLY the
original number of windows per epoch. It does not guarantee exact equal counts
in every finite draw. For two arms the reusable sampler balances observed joint
phase tuples, not each arm independently. This launcher currently targets ToolHang.

The sampler derives weights only from the training split. Its private RNG is
seed + completed epoch; restart preserves that epoch's sampling rule. This is
not a claim of bitwise deterministic full training across hardware or restarts.

## Label provenance

For a quick pilot `prepare_action_slices.py --weak-event-labels` labels grasp /
transport / align / release from gripper transitions and a fixed pre-release
window. These are weak offline action-event labels, NOT validated ToolHang
subtasks (frame grasp / frame insertion / tool grasp / tool hanging). Results
must be described as event-balanced sampling, not oracle task-stage routing.
For semantic-stage claims validate or manually provide the phase manifest first.

`--stored-actions-absolute` is an explicit caller assertion for known converted
7D files whose old metadata still says delta. It does not detect conversion,
modify the dataset, or make a raw delta file valid. The dataset expands stored
axis-angle 7D to policy rotation6D 10D as before.

## Launch

From `SAMP_Diff_v1`, with an existing absolute dataset:

```bash
python scripts/prepare_action_slices.py --dataset /path/low_dim_abs.hdf5 \
  --output data/phase_labels/toolhang_events.json \
  --weak-event-labels --stored-actions-absolute

python scripts/train_toolhang_slice_ablation.py \
  --dataset /path/low_dim_abs.hdf5 \
  --manifest data/phase_labels/toolhang_events.json \
  --output data/outputs/slice_ablation/toolhang_balanced_seed42_v1 \
  --variant mixed --balance-fraction 0.10 --stored-actions-absolute
```

Optional `--baseline-config /path/to/original/.hydra/config.yaml` copies the
actual reference policy/optimizer settings. Otherwise defaults match the
fixed ToolHang baseline command in this study: batch64, seed42, 5000 epochs,
aligned group history, no latch/phase loss/profile switching, eval every50 on
50 test episodes with4 videos, checkpoints every50. Both variants can be
launched with this same script (`--variant baseline|balanced|mixed`). For a controlled
comparison use the same dataset, split, update budget and eval seeds. A previous
0.36 report is user-reported, not a result reproduced by these scripts.

The launcher saves `sampling_protocol.json`, manifest hash and composed config.
It rejects output overwrite. For continuation use the SAME arguments plus
`--resume`. A valid `latest.ckpt`, original launch config and matching sampling
protocol are required. Resume keeps optimizer, EMA and epoch via the existing
workspace resume path; it never starts over silently or changes the LR horizon.

## Slurm (existing school cluster)

```bash
export SAMP_PYTHON="$HOME/.conda/envs/samp-robodiff310/bin/python"
export DATASET="$PWD/data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5"
export RUN_NAME=toolhang_event_mix90_10_seed42_v2
export SLICE_VARIANT=mixed
export BALANCE_FRACTION=0.10
export ALLOW_WEAK_SLICES=1   # explicit pilot label choice
sbatch --account=ChingWenMa scripts/slurm_toolhang_slice_ablation.sh
```

The job first checks ToolHang registration and a CUDA FFT backward pass. It
generates weak labels only if explicitly allowed and MANIFEST does not exist.
Set MANIFEST to a reviewed JSON to avoid automatic labeling. Resubmitting the
same RUN_NAME resumes its latest checkpoint after validating the protocol;
there is no automatic job resubmission. Use a new RUN_NAME for a new experiment.

Slurm requests h200q,1GPU,16CPUs,170GiB and48h. These are site-specific. GPU
visibility is left to Slurm. Existing MuJoCo/OSMesa libraries must work in that
environment. The dataset and original baseline output are not uploaded by Git.
Check disk quota: storing a full checkpoint every50 across5000 epochs can use
tens of GiB. This script intentionally does not delete old results.

## Verification scope

CPU tests check sampling mass, epoch length, validation isolation, default
baseline-vs-balanced config equality, resume protocol guards, and source hooks.
MuJoCo success rates, validated semantic phase labels, and actual cluster
execution have NOT been verified locally. No 0.7/0.8 success guarantee is made.
