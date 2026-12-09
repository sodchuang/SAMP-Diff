"""Keep baseline chunks/normalizer, supplement only audited insertion windows."""
import copy
import json
import pathlib
import h5py
import numpy as np
from diffusion_policy.dataset.base_dataset import BaseLowdimDataset
from diffusion_policy.common.insertion_windows import episode_digest, InsertionFocusedSampler, execution_context


class InsertionFocusedDataset(BaseLowdimDataset):
    def __init__(self, dataset, dataset_path, manifest_path, n_obs_steps,
                 n_action_steps=8, oa_step_convention=True,
                 focus_fraction=.1, sampler_seed=42, audit_dir=None):
        self.dataset, self.n_obs_steps = dataset, int(n_obs_steps)
        self.fraction, self.seed, self.is_training = float(focus_fraction), int(sampler_seed), True
        self.n_action_steps, self.oa_step_convention = int(n_action_steps), bool(oa_step_convention)
        self.audit_dir = audit_dir
        with open(manifest_path, encoding='utf-8') as file:
            self.manifest = json.load(file)
        if (self.manifest.get('kind') != 'toolhang_native_insertion_windows'
                or self.manifest.get('schema_version') != 1
                or not self.manifest.get('verification', {}).get('passed', False)):
            raise ValueError('a passed native-state AND one-step replay audit is required')
        self.ends = np.asarray(dataset.replay_buffer.episode_ends)
        self.starts = np.r_[0, self.ends[:-1]]
        if len(self.manifest['demos']) != len(self.ends):
            raise ValueError('manifest/replay episode counts differ')
        with h5py.File(dataset_path, 'r') as file:
            for episode, (start, end) in enumerate(zip(self.starts, self.ends)):
                key = f'demo_{episode}'
                row = self.manifest['demos'][key]
                if row['length'] != int(end-start):
                    raise ValueError(f'{key}: prefix truncation/length mismatch')
                raw = file['data'][key]
                if row['sha256'] != episode_digest(raw['states'][:], raw['actions'][:],
                    *(raw['obs'][name][:] for name in
                      ('object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos'))):
                    raise ValueError(f'{key}: labels were produced from different states/actions')
                window = row['window']
                if window and not 0 <= window['start'] <= window['anchor'] < window['end'] <= row['length']:
                    raise ValueError(f'{key}: invalid insertion window')
        for key in ('gripper_close_threshold', 'gripper_close_is_greater'):
            if hasattr(dataset, key):
                setattr(self, key, getattr(dataset, key))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]

    def get_training_sampler(self):
        if not self.is_training:
            return None
        mask = []
        contexts = []
        for index in self.dataset.sampler.indices:
            episode, step, end, real = execution_context(index, self.ends,
                self.n_obs_steps, self.n_action_steps, self.oa_step_convention)
            row = self.manifest['demos'][f'demo_{episode}']
            window = row['window']
            mask.append(bool(real and window and window['start'] <= step and end <= window['end']))
            contexts.append(dict(episode=episode, execution_start=step, execution_end=end,
                                 real_execution=bool(real)))
        sampler = InsertionFocusedSampler(mask, self.fraction, self.seed)
        print(f'[Insertion focus] train_windows={len(mask)} verified_focus={sum(mask)} '
              f'original={1-self.fraction:.0%} focus_supplement={self.fraction:.0%}; '
              'same epoch length; no policy/phase/history changes')
        if self.audit_dir:
            destination = pathlib.Path(self.audit_dir)
            destination.mkdir(parents=True, exist_ok=True)
            draw = np.asarray(list(sampler))
            base_mass = float(np.mean(mask))
            extra = round(len(mask)*self.fraction)
            record = dict(train_windows=len(mask), focus_windows=int(sum(mask)),
                original_draws=len(mask)-extra, supplemental_draws=extra,
                original_focus_mass=base_mass,
                expected_focus_mass=(1-extra/len(mask))*base_mass+extra/len(mask),
                observed_epoch0_focus_mass=float(np.mean(np.asarray(mask)[draw])),
                unique_draws=int(len(np.unique(draw))), examples=[])
            for category in (True, False):
                examples = np.flatnonzero(np.asarray(mask) == category)[:3]
                for sample in examples:
                    item = self.dataset[int(sample)]
                    name = f'{"focus" if category else "background"}_{sample}.npz'
                    np.savez_compressed(destination/name, **{
                        key: value.detach().cpu().numpy() for key, value in item.items()})
                    record['examples'].append(dict(sample=int(sample), focus=category,
                        file=name, **contexts[int(sample)]))
            (destination/'sampling_audit.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        return sampler

    def get_validation_dataset(self):
        result = copy.copy(self)
        result.dataset = self.dataset.get_validation_dataset()
        result.is_training = False
        return result

    def get_normalizer(self, **kwargs):
        return self.dataset.get_normalizer(**kwargs)

    def get_all_actions(self):
        return self.dataset.get_all_actions()
