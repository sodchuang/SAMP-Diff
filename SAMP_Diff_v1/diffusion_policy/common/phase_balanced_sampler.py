"""Equal expected mass per observed phase, same sample count per epoch."""
import collections
import torch
from torch.utils.data import Sampler


class PhaseBalancedSampler(Sampler):
    def __init__(self, phase_keys, seed=42):
        if not phase_keys:
            raise ValueError('cannot balance an empty training split')
        counts = collections.Counter(phase_keys)
        if len(counts) < 2:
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
        return iter(torch.multinomial(self.weights, len(self), replacement=True,
                                     generator=generator).tolist())
