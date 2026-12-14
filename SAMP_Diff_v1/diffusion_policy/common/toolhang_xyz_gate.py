"""V5: a fixed, causal proxy for being near the ToolHang insertion pose."""
import numpy as np
import torch


OBS_KEYS = ('object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos')
LOOKBACK = 48


def pose_features(pos, fingers):
    # Panda fingers move in opposite directions. Never read future actions,
    # privileged simulator state, or task success in the online rule.
    width = (fingers[..., :1] - fingers[..., 1:2]).abs()
    return torch.cat((pos, width), dim=-1)


class ToolHangXYZGate(torch.nn.Module):
    def __init__(self, bounds):
        super().__init__()
        limits = torch.tensor(list(map(list, bounds)), dtype=torch.float32)
        if (limits.shape != (2, 4) or not torch.isfinite(limits).all()
                or not (limits[0] < limits[1]).all()):
            raise ValueError('expected finite lower/upper bounds for XYZ and finger width')
        # Persist on V5 only: an old evaluator accepting **kwargs must fail
        # strict loading instead of silently evaluating V5 as V3.
        self.register_buffer('limits', limits)

    def contains(self, features):
        return ((features >= self.limits[0]) & (features <= self.limits[1])).all(-1)

    def forward(self, raw_obs, n_obs_steps):
        if raw_obs.ndim != 3 or raw_obs.shape[-1] != 53 or not 1 <= n_obs_steps <= raw_obs.shape[1]:
            raise ValueError('expected raw ToolHang observations [B,T,53]')
        now = raw_obs[:, n_obs_steps - 1]
        return self.contains(pose_features(now[:, 44:47], now[:, 51:53]))


def calibrate_gate(data, manifest, train_mask):
    """Use only training demos. Time labels calibrate the box, never switch it."""
    if (manifest.get('phase_source') != 'native_frame_assembled_state_replay'
            or manifest.get('schema_version') != 1
            or not manifest.get('verification', {}).get('passed')
            or len(data) != len(train_mask) or len(manifest['demos']) != len(data)):
        raise ValueError('V5 requires matching verified native insertion windows')
    examples, traces = [], []
    for i in np.flatnonzero(train_mask):
        key = f'demo_{i}'
        demo, row = data[key], manifest['demos'][key]
        obs, length = demo['obs'], len(demo['actions'])
        if row['length'] != length or any(obs[k].shape != (length, dim)
                for k, dim in zip(OBS_KEYS, (44, 3, 4, 2))):
            raise ValueError(f'{key}: unexpected ToolHang observation layout or length')
        features = pose_features(*(torch.as_tensor(obs[k][:], dtype=torch.float32)
                                   for k in (OBS_KEYS[1], OBS_KEYS[3])))
        if not torch.isfinite(features).all():
            raise ValueError(f'{key}: nonfinite pose')
        window = row['window']
        if not window:
            traces.append((features, None))
            continue
        anchor = window['anchor']
        if not 0 <= window['start'] <= anchor < window['end'] <= length:
            raise ValueError(f'{key}: invalid anchor')
        start = max(window['start'], anchor - LOOKBACK)
        if start == anchor:
            raise ValueError(f'{key}: missing pre-insertion history')
        examples.append(features[start:anchor])
        traces.append((features, (start, anchor, window['end'])))
    if not examples:
        raise ValueError('no pre-insertion poses in training split')

    # Robust envelope plus small margins (m). These are pilot parameters,
    # not success thresholds. Report off-window hits as well as coverage.
    limits = torch.quantile(torch.cat(examples), torch.tensor([.025, .975]), dim=0)
    margin = torch.tensor([.01, .01, .01, .003])
    bounds = torch.stack((limits[0] - margin, limits[1] + margin)).tolist()
    gate = ToolHangXYZGate(bounds)
    counts = {}
    for features, interval in traces:
        hits = gate.contains(features)
        if interval is None:
            sections = {'unanchored': hits}
        else:
            start, anchor, end = interval
            sections = dict(early=hits[:start], approach=hits[start:anchor],
                            assembled_window=hits[anchor:end], later=hits[end:])
        for name, part in sections.items():
            stats = counts.setdefault(name, {'hits': 0, 'frames': 0})
            stats['hits'] += int(part.sum())
            stats['frames'] += len(part)
    for stats in counts.values():
        stats['rate'] = stats['hits'] / stats['frames'] if stats['frames'] else None
    if not counts['approach']['hits'] or all(s['hits'] == s['frames'] for s in counts.values()):
        raise ValueError('degenerate V5 pose gate: never active on approach or always active')
    return dict(bounds=bounds, lookback=LOOKBACK, train_demos=len(traces),
                anchored_train_demos=len(examples), frame_audit=counts)
