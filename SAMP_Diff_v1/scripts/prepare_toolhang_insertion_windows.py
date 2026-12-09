"""Offline native-state insertion audit; no policy training or formal rollout eval."""
import argparse
import json
import pathlib
import sys
import numpy as np
import h5py

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffusion_policy.common.insertion_windows import insertion_window, episode_digest


def audit_dataset(path, env, before=96, after=16, hold=10, verify_demos=3,
                  obs_tolerance=1e-4, position_tolerance=.01, rotation_tolerance=.1,
                  minimum_coverage=.9):
    if verify_demos < 1 or not 0 < minimum_coverage <= 1:
        raise ValueError('require at least one replay demo and positive coverage')
    report = {'schema_version': 1, 'kind': 'toolhang_native_insertion_windows',
              'phase_source': 'native_frame_assembled_state_replay',
              'parameters': dict(before=before, after=after, hold=hold), 'demos': {}}
    observation_error, position_error, rotation_error, checks, found = 0., 0., 0., 0, 0
    with h5py.File(path, 'r') as file:
        keys = sorted(file['data'], key=lambda key: int(key.split('_')[-1]))
        if keys != [f'demo_{i}' for i in range(len(keys))] or not keys:
            raise ValueError('expected nonempty contiguous demo_0..demo_N keys')
        for number, key in enumerate(keys):
            demo = file['data'][key]
            states, actions = demo['states'][:], demo['actions'][:]
            if (states.ndim != 2 or len(states) != len(actions) or len(states) < 2 or actions.shape[1:] != (7,)
                    or not np.isfinite(states).all() or not np.isfinite(actions).all()):
                raise ValueError(f'{key}: invalid states/actions')
            env.reset()
            flags = []
            for step, state in enumerate(states):
                env.reset_to({'states': state})  # no incompatible legacy XML reload
                actual = env.get_observation()
                for name in ('object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos'):
                    expected = demo['obs'][name][step]
                    value = np.asarray(actual[name])
                    if (value.shape != expected.shape or not np.isfinite(value).all()
                            or not np.isfinite(expected).all()):
                        raise ValueError(f'{key}/{step}/{name}: observation layout/finite check failed')
                    observation_error = max(observation_error, float(np.max(np.abs(value-expected))))
                flags.append(bool(env.env._check_frame_assembled()))
            window = insertion_window(flags, before, after, hold)
            found += int(window is not None)
            report['demos'][key] = dict(length=len(states), window=window,
                sha256=episode_digest(states, actions, *(demo['obs'][name][:] for name in
                    ('object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos'))),
                assembled_frames=int(sum(flags)))
            if number < verify_demos:
                anchor = window['anchor'] if window else len(states)//2
                indices = sorted({0, max(0, anchor-before), max(0, anchor-8), min(anchor, len(states)-2)})
                for step in indices:
                    env.reset()
                    env.reset_to({'states': states[step]})
                    env.step(actions[step])
                    actual = env.get_observation()
                    reference = demo['obs/robot0_eef_pos'][step+1]
                    pos = float(np.linalg.norm(np.asarray(actual['robot0_eef_pos'])-reference))
                    a = np.asarray(actual['robot0_eef_quat'], dtype=float)
                    b = demo['obs/robot0_eef_quat'][step+1].astype(float)
                    denominator = np.linalg.norm(a)*np.linalg.norm(b)
                    angle = float(2*np.arccos(np.clip(abs(np.dot(a,b))/denominator, 0, 1))) if denominator else float('inf')
                    if not np.isfinite(pos) or not np.isfinite(angle):
                        raise ValueError(f'{key}/{step}: nonfinite one-step replay')
                    position_error, rotation_error = max(position_error, pos), max(rotation_error, angle)
                    checks += 1
                report['demos'][key]['native_assembled_trace'] = [int(v) for v in flags]
            print(f'[AUDIT] {key}: window={window}', flush=True)
    verification = dict(observation_max_error=observation_error,
        one_step_position_max_error_m=position_error, one_step_rotation_max_error_rad=rotation_error,
        one_step_checks=checks, event_coverage=found/len(keys),
        limits=dict(observation=obs_tolerance, position_m=position_tolerance,
                    rotation_rad=rotation_tolerance, minimum_coverage=minimum_coverage))
    verification['passed'] = bool(checks and observation_error <= obs_tolerance
        and position_error <= position_tolerance and rotation_error <= rotation_tolerance
        and found/len(keys) >= minimum_coverage)
    report['verification'] = verification
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--stored-actions-absolute', action='store_true')
    parser.add_argument('--before', type=int, default=96)
    parser.add_argument('--after', type=int, default=16)
    parser.add_argument('--hold', type=int, default=10)
    args = parser.parse_args()
    output = pathlib.Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError('refusing to overwrite insertion manifest')
    import robomimic.utils.file_utils as F
    import robomimic.utils.env_utils as E
    import robomimic.utils.obs_utils as O
    import robosuite
    meta = F.get_env_metadata_from_dataset(args.dataset)
    if ''.join(c for c in meta['env_name'].lower() if c.isalnum()) != 'toolhang':
        raise ValueError('ToolHang only')
    controller = meta['env_kwargs']['controller_configs']
    if controller.get('control_delta', True) and not args.stored_actions_absolute:
        raise ValueError('use a known absolute dataset; explicit legacy metadata assertion required')
    controller['control_delta'] = False  # in-memory only; never rewrite HDF5
    O.initialize_obs_utils_with_obs_specs({'obs': {'low_dim': [
        'object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos']}})
    env = E.create_env_from_metadata(env_meta=meta, render=False,
                                    render_offscreen=False, use_image_obs=False)
    try:
        report = audit_dataset(args.dataset, env, args.before, args.after, args.hold)
    finally:
        env.env.close()
    report['robosuite_version'] = robosuite.__version__
    report['dataset'] = str(pathlib.Path(args.dataset).expanduser().resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    audit_path = output.with_suffix(output.suffix+'.audit.json')
    audit_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report['verification'], indent=2), flush=True)
    if not report['verification']['passed']:
        raise RuntimeError(f'audit failed; do NOT train; inspect {audit_path}')
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f'[PASS] insertion manifest: {output}')


if __name__ == '__main__':
    main()
