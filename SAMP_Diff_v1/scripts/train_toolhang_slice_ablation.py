"""ToolHang sampling controls and optional V5 observation-gated XYZ ablation."""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build_config(args):
    import h5py
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    if args.baseline_config:
        cfg = OmegaConf.load(pathlib.Path(args.baseline_config).expanduser().resolve())
    else:
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / 'config_task/low_dim')):
            cfg = compose(config_name='tool_hang_ph')
        with open_dict(cfg):
            # Matches the fixed baseline command used for this study.
            cfg.policy.action_group_history_params.enabled = True
            cfg.policy.history_training_mode = 'aligned'
            cfg.policy.action_group_timing_params = None
            cfg.policy.action_phase_loss_params = None
            cfg.policy.fixed_phase_prior_params = {'enabled': False}
            cfg.task.dataset.episode_prefix_enabled = False
            cfg.task.dataset.normalizer_use_full_dataset = False
    dataset = pathlib.Path(args.dataset).expanduser().resolve()
    with h5py.File(dataset, 'r') as file:
        meta = json.loads(file['data'].attrs['env_args'])
        if ''.join(c for c in meta['env_name'].lower() if c.isalnum()) != 'toolhang':
            raise ValueError('this controlled experiment requires a ToolHang dataset')
        controller = meta['env_kwargs']['controller_configs']
        if controller.get('control_delta', True) and not args.stored_actions_absolute:
            raise ValueError('legacy abs metadata: supply --stored-actions-absolute only for known converted actions')
        for key, demo in file['data'].items():
            if demo['actions'].shape[-1] != 7:
                raise ValueError(f'{key}: expected stored 7D absolute axis-angle actions')
        obs_dim = sum(file['data/demo_0/obs'][k].shape[-1] for k in cfg.task.dataset.obs_keys)
    if (cfg.policy.get('fixed_phase_prior_params') or {}).get('enabled', False):
        raise ValueError('reference must not enable phase profiles')
    with open_dict(cfg):
        cfg.action_dim, cfg.obs_dim = 10, obs_dim
        cfg.task.dataset_path = str(dataset)
        cfg.task.dataset.dataset_path = str(dataset)
        cfg.task.dataset.abs_action = True
        cfg.task.env_runner.dataset_path = str(dataset)
        cfg.task.env_runner.abs_action = True
        cfg.task.abs_action = True
        cfg.data_split.seed = args.seed
        if cfg.task.dataset.get('episode_prefix_enabled', False) or cfg.task.dataset.get('event_oversample_enabled', False):
            raise ValueError('prefix/event oversampling must be off for the sampling-only baseline')
        if args.variant in ('balanced', 'mixed'):
            if not args.manifest:
                raise ValueError('--manifest is required for balanced/mixed sampling')
            manifest = pathlib.Path(args.manifest).expanduser().resolve()
            base = OmegaConf.to_container(cfg.task.dataset, resolve=True)
            cfg.task.dataset = {
                '_target_': 'diffusion_policy.dataset.sliced_robomimic_dataset.SlicedRobomimicDataset',
                'dataset': base, 'manifest_path': str(manifest), 'action_dim': 10,
                'n_obs_steps': cfg.n_obs_steps, 'n_action_steps': cfg.n_action_steps,
                'balance_phases': True, 'sampler_seed': args.seed,
                'balance_fraction': 1.0 if args.variant == 'balanced' else args.balance_fraction}
        elif args.variant in ('insert_focus', 'insert_xyz_reset'):
            if not args.manifest:
                raise ValueError('--manifest from prepare_toolhang_insertion_windows.py is required')
            if cfg.n_latency_steps != 0:
                raise ValueError('insert_focus currently requires zero action latency')
            verification = json.loads(pathlib.Path(args.manifest).expanduser().read_text(encoding='utf-8'))
            if (verification.get('kind') != 'toolhang_native_insertion_windows'
                    or not verification.get('verification', {}).get('passed', False)):
                raise ValueError('insert_focus refuses weak labels or failed replay audits')
            base = OmegaConf.to_container(cfg.task.dataset, resolve=True)
            if args.variant == 'insert_xyz_reset':
                from diffusion_policy.common.sampler import get_val_mask, downsample_mask
                from diffusion_policy.common.toolhang_xyz_gate import OBS_KEYS, calibrate_gate
                if (tuple(base['obs_keys']) != OBS_KEYS or tuple(cfg.task.env_runner.obs_keys) != OBS_KEYS
                        or cfg.task.env_runner.n_latency_steps != 0 or obs_dim != 53
                        or cfg.n_obs_steps != 2 or not cfg.oa_step_convention):
                    raise ValueError('V5 requires standard ToolHang PH observations and zero latency')
                with h5py.File(dataset, 'r') as file:
                    train = ~get_val_mask(len(file['data']), base['val_ratio'], base['seed'])
                    train = downsample_mask(train, base['max_train_episodes'], base['seed'])
                    audit = calibrate_gate(file['data'], verification, train)
                cfg.policy.toolhang_xyz_bounds = audit['bounds']
                cfg.toolhang_xyz_audit = audit
                print('[V5] training-split gate audit:', json.dumps(audit), flush=True)
            cfg.task.dataset = {
                '_target_': 'diffusion_policy.dataset.insertion_focused_dataset.InsertionFocusedDataset',
                'dataset': base, 'dataset_path': str(dataset),
                'manifest_path': str(pathlib.Path(args.manifest).expanduser().resolve()),
                'n_obs_steps': cfg.n_obs_steps, 'n_action_steps': cfg.n_action_steps,
                'oa_step_convention': cfg.oa_step_convention,
                'focus_fraction': args.balance_fraction, 'sampler_seed': args.seed,
                'audit_dir': str(pathlib.Path(args.output).expanduser().resolve()/'sampling_audit')}
        cfg.training.seed = args.seed
        cfg.data_split.seed = args.seed
        cfg.training.device = args.device
        cfg.training.num_epochs = args.epochs
        cfg.training.rollout_every = None if args.train_only else args.rollout_every
        cfg.training.checkpoint_every = args.checkpoint_every
        cfg.training.resume = args.resume
        cfg.training.resume_from_path = (str(pathlib.Path(args.output).expanduser().resolve() / 'checkpoints/latest.ckpt')
                                         if args.resume else None)
        cfg.dataloader.batch_size = args.batch_size
        cfg.val_dataloader.batch_size = args.batch_size
        cfg.task.env_runner.n_envs = args.n_envs
        cfg.task.env_runner.n_test = 50
        cfg.task.env_runner.n_test_vis = args.n_test_vis
        cfg.task.env_runner.n_train = 0
        cfg.task.env_runner.n_train_vis = 0
        cfg.logging.mode = 'disabled'
        cfg.logging.name = pathlib.Path(args.output).name
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--manifest')
    parser.add_argument('--baseline-config', help='optional original baseline .hydra/config.yaml')
    parser.add_argument('--output', required=True)
    parser.add_argument('--variant', choices=['baseline', 'balanced', 'mixed', 'insert_focus',
                                              'insert_xyz_reset'], default='mixed')
    parser.add_argument('--balance-fraction', type=float, default=0.1,
                        help='supplement fraction for mixed and native insertion variants')
    parser.add_argument('--stored-actions-absolute', action='store_true')
    parser.add_argument('--epochs', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--n-envs', type=int, default=4)
    parser.add_argument('--n-test-vis', type=int, default=4)
    parser.add_argument('--rollout-every', type=int, default=50)
    parser.add_argument('--train-only', action='store_true',
                        help='Do not construct simulator workers or run environment eval; evaluate checkpoints elsewhere.')
    parser.add_argument('--checkpoint-every', type=int, default=50)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.n_test_vis <= 50:
        parser.error('--n-test-vis must be between 0 and 50')
    if not 0 <= args.balance_fraction <= 1:
        parser.error('--balance-fraction must be finite and between 0 and 1')
    from omegaconf import OmegaConf
    output = pathlib.Path(args.output).expanduser().resolve()
    if output.exists() and not args.resume:
        raise FileExistsError('use a new output directory; existing runs are never overwritten')
    config_dir = output / 'launch_config'
    record = vars(args).copy()
    record['effective_balance_fraction'] = (args.balance_fraction if args.variant in ('mixed', 'insert_focus', 'insert_xyz_reset')
                                             else float(args.variant == 'balanced'))
    if args.manifest:
        path = pathlib.Path(args.manifest).expanduser()
        record['manifest_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        record['phase_source'] = json.loads(path.read_text(encoding='utf-8')).get('phase_source')
    protocol = output / 'sampling_protocol.json'
    if args.resume:
        checkpoint = output / 'checkpoints/latest.ckpt'
        if not checkpoint.is_file() or not protocol.is_file():
            raise FileNotFoundError('resume requires latest.ckpt and sampling_protocol.json')
        saved = json.loads(protocol.read_text(encoding='utf-8'))
        if saved.get('train_only', False) != args.train_only:
            raise ValueError('resume protocol mismatch: train_only; use a new run name')
        if saved.get('n_test_vis', 4) != args.n_test_vis:
            raise ValueError('resume protocol mismatch: n_test_vis; use a new run name')
        legacy_fraction = float(saved.get('variant') == 'balanced')
        if saved.get('effective_balance_fraction', legacy_fraction) != record['effective_balance_fraction']:
            raise ValueError('resume protocol mismatch: effective_balance_fraction; use a NEW run for a new recipe')
        # A timed-out job resumes the SAME experiment, not a new sampling recipe.
        for key in ('variant', 'seed', 'batch_size', 'epochs', 'rollout_every', 'checkpoint_every',
                    'n_envs', 'manifest_sha256', 'stored_actions_absolute'):
            if saved.get(key) != record.get(key):
                raise ValueError(f'resume protocol mismatch: {key}')
        for key in ('dataset', 'manifest', 'baseline_config'):
            a, b = saved.get(key), record.get(key)
            if bool(a) != bool(b) or (a and pathlib.Path(a).expanduser().resolve() != pathlib.Path(b).expanduser().resolve()):
                raise ValueError(f'resume source mismatch: {key}')
        with zipfile.ZipFile(checkpoint) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f'incomplete checkpoint member: {bad}')
        cfg = OmegaConf.load(config_dir / 'config.yaml')
        cfg.training.resume = True
        cfg.training.resume_from_path = str(checkpoint)
        cfg.training.device = args.device
        print('[RESUME] verified protocol and checkpoint; continuing optimizer/EMA/epoch', flush=True)
    else:
        cfg = build_config(args)
        output.mkdir(parents=True)
        config_dir.mkdir()
        if args.variant == 'insert_xyz_reset':
            record['xyz_gate'] = OmegaConf.to_container(cfg.toolhang_xyz_audit)
        protocol.write_text(json.dumps(record, indent=2), encoding='utf-8')
    # Save resume flags outside the immutable original launch config.
    launch_dir = output / ('resume_config' if args.resume else 'launch_config')
    launch_dir.mkdir(exist_ok=True)
    OmegaConf.save(cfg, launch_dir / 'config.yaml')
    if args.variant == 'insert_xyz_reset':
        print('[V5] causal XYZ reset; fixed rotation, gripper, steps and insertion sampling', flush=True)
    else:
        print('[ABLATION] fixed policy/history/steps; only training window sampling differs', flush=True)
    if not args.dry_run:
        subprocess.run([sys.executable, '-u', str(ROOT / 'train.py'), '--config-path', str(launch_dir),
                        '--config-name', 'config', f'hydra.run.dir={output}'], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
