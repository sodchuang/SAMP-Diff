"""Offline windows anchored to verified native frame-assembly state events."""
import hashlib
import numpy as np
import torch
from torch.utils.data import Sampler


def insertion_window(flags, before=96, after=16, hold=10):
    if before < 0 or after < 0 or hold < 1:
        raise ValueError('invalid window/hold lengths')
    consecutive = 0
    for index, assembled in enumerate(flags):
        consecutive = consecutive + 1 if assembled else 0
        if consecutive >= hold:
            anchor = index - hold + 1
            return {'start': max(0, anchor-before),
                    'end': min(len(flags), index+after+1), 'anchor': anchor}
    return None


def execution_context(index, episode_ends, n_obs_steps, n_action_steps, oa_step_convention=True):
    """Map a SequenceSampler row to real executed frames; never clamp padding."""
    begin, end, sample_begin, sample_end = map(int, index)
    episode = int(np.searchsorted(episode_ends, begin, side='right'))
    if episode >= len(episode_ends):
        raise ValueError('window begins outside replay buffer')
    episode_begin = int(episode_ends[episode-1]) if episode else 0
    episode_end = int(episode_ends[episode])
    if not episode_begin <= begin < end <= episode_end or end-begin != sample_end-sample_begin:
        raise ValueError('invalid/cross-episode sampler window')
    offset = n_obs_steps-1 if oa_step_convention else n_obs_steps
    first = begin-sample_begin-episode_begin+offset
    last = first+n_action_steps
    return episode, first, last, first >= 0 and last <= episode_end-episode_begin


def episode_digest(states, actions, *observations):
    digest = hashlib.sha256()
    for value in (states, actions, *observations):
        value = np.ascontiguousarray(value)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


class InsertionFocusedSampler(Sampler):
    def __init__(self, mask, fraction=.1, seed=42):
        self.mask = torch.as_tensor(mask, dtype=torch.bool)
        if self.mask.ndim != 1 or not len(self.mask) or not self.mask.any():
            raise ValueError('no verified insertion windows in the training split')
        if not 0 <= fraction <= 1:
            raise ValueError('focus fraction must be finite and in [0,1]')
        self.fraction, self.seed, self.epoch = float(fraction), int(seed), 0
        self.candidates = self.mask.nonzero().flatten()

    def __len__(self):
        return len(self.mask)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed+self.epoch)
        extra = round(len(self)*self.fraction)
        original = torch.randperm(len(self), generator=generator)[:len(self)-extra]
        if extra:
            selected = torch.randint(len(self.candidates), (extra,), generator=generator)
            original = torch.cat((original, self.candidates[selected]))
            original = original[torch.randperm(len(self), generator=generator)]
        return iter(original.tolist())
