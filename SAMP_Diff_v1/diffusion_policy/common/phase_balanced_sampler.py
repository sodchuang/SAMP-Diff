"""Original-window sampling with an optional phase-balanced supplement."""
import collections
import math
import torch
from torch.utils.data import Sampler


class PhaseBalancedSampler(Sampler):
    def __init__(self, phase_keys, seed=42, balance_fraction=1.0):
        if not phase_keys:
            raise ValueError('cannot balance an empty training split')
        self.balance_fraction = float(balance_fraction)
        if not math.isfinite(self.balance_fraction) or not 0 <= self.balance_fraction <= 1:
            raise ValueError('balance_fraction must be finite and between 0 and 1')
        counts = collections.Counter(phase_keys)
        if len(counts) < 2 and self.balance_fraction > 0:
            raise ValueError('phase balancing needs at least two observed training phases')
        self.counts = dict(counts)
        self.weights = torch.tensor([1. / counts[key] for key in phase_keys], dtype=torch.double)
        self.seed, self.epoch = int(seed), 0

    def __len__(self):
        return len(self.weights)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        supplement = round(len(self) * self.balance_fraction)
        original = len(self) - supplement
        if original == 0:
            # Preserve the previous fully balanced recipe and RNG sequence.
            return iter(torch.multinomial(self.weights, len(self), replacement=True,
                                         generator=generator).tolist())
        # Original portion uses a uniform subset WITHOUT replacement, as in
        # the baseline shuffle. Only the supplement may repeat rare windows.
        indices = torch.randperm(len(self), generator=generator)[:original]
        if supplement:
            extra = torch.multinomial(self.weights, supplement, replacement=True,
                                      generator=generator)
            indices = torch.cat((indices, extra))
            indices = indices[torch.randperm(len(self), generator=generator)]
        return iter(indices.tolist())
