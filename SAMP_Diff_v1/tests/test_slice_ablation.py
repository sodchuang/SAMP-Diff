import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffusion_policy.common.phase_balanced_sampler import PhaseBalancedSampler


class SliceAblationTests(unittest.TestCase):
    def test_balanced_expected_mass_and_fixed_length(self):
        sampler = PhaseBalancedSampler([(0,)]*9900 + [(1,)]*100, seed=42)
        draw = list(sampler)
        self.assertEqual(len(draw), 10000)
        self.assertTrue(4700 < sum(i >= 9900 for i in draw) < 5300)
        self.assertEqual(draw, list(sampler))
        sampler.set_epoch(10)
        later = list(sampler)
        self.assertNotEqual(draw, later)
        restored = PhaseBalancedSampler([(0,)]*9900 + [(1,)]*100, seed=42)
        restored.set_epoch(10)
        self.assertEqual(later, list(restored))

    def test_empty_split_rejected(self):
        with self.assertRaises(ValueError):
            PhaseBalancedSampler([])

    def test_mixed_recipe_preserves_original_mass_and_budget(self):
        keys = [(0,)]*9900 + [(1,)]*100
        sampler = PhaseBalancedSampler(keys, seed=42, balance_fraction=.1)
        with patch('torch.multinomial', wraps=torch.multinomial) as balanced_draw:
            draw = list(sampler)
        self.assertEqual(balanced_draw.call_args.args[1], 1000)
        self.assertEqual(len(draw), 10000)
        self.assertGreaterEqual(len(set(draw)), 9000)
        # Minority expected mass: .9*.01 + .1*.5 = .059, not .5.
        self.assertTrue(400 < sum(i >= 9900 for i in draw) < 800)
        sampler.set_epoch(7)
        restored = PhaseBalancedSampler(keys, seed=42, balance_fraction=.1)
        restored.set_epoch(7)
        self.assertEqual(list(sampler), list(restored))
        pure_original = list(PhaseBalancedSampler(keys, balance_fraction=0))
        self.assertEqual(len(set(pure_original)), 10000)
        for ratio in (-.1, 1.1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                PhaseBalancedSampler(keys, balance_fraction=ratio)

    def test_config_comparison_and_resume_guards(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = pathlib.Path(temporary)
            dataset = folder / 'legacy_abs.hdf5'
            manifest = folder / 'phases.json'
            with h5py.File(dataset, 'w') as f:
                data = f.create_group('data')
                data.attrs['env_args'] = json.dumps({'env_name': 'ToolHang', 'env_kwargs': {
                    'controller_configs': {'control_delta': True}}})
                demo = data.create_group('demo_0')
                demo['actions'] = np.zeros((8, 7))
                obs = demo.create_group('obs')
                for key, dim in [('object', 44), ('robot0_eef_pos', 3),
                                 ('robot0_eef_quat', 4), ('robot0_gripper_qpos', 2)]:
                    obs[key] = np.zeros((8, dim))
            manifest.write_text(json.dumps({'schema_version': 1, 'phase_source': 'manual',
                'kind': 'toolhang_native_insertion_windows', 'verification': {'passed': True},
                'action_dim': 10, 'demos': {'demo_0': {'length': 8, 'arms': {'arm0': [
                    {'start': 0, 'end': 8, 'phase': 'grasp'}]}}}}), encoding='utf-8')
            def command(variant, **extra):
                result = [sys.executable, str(ROOT / 'scripts/train_toolhang_slice_ablation.py'),
                    '--dataset', str(dataset), '--manifest', str(manifest), '--variant', variant,
                    '--output', str(folder / variant), '--stored-actions-absolute', '--dry-run']
                for key, value in extra.items():
                    result += ['--'+key] + ([] if value is True else [str(value)])
                return subprocess.run(result, capture_output=True, text=True)
            for variant in ('baseline', 'balanced', 'mixed', 'insert_focus'):
                result = command(variant)
                self.assertEqual(result.returncode, 0, result.stderr)
            baseline = OmegaConf.load(folder / 'baseline/launch_config/config.yaml')
            balanced = OmegaConf.load(folder / 'balanced/launch_config/config.yaml')
            for key in ('policy', 'training', 'dataloader', 'val_dataloader', 'data_split'):
                self.assertEqual(OmegaConf.to_container(baseline[key]), OmegaConf.to_container(balanced[key]))
            self.assertEqual(balanced.task.dataset.dataset, baseline.task.dataset)
            mixed = OmegaConf.load(folder / 'mixed/launch_config/config.yaml')
            self.assertEqual(mixed.task.dataset.balance_fraction, .1)
            self.assertEqual(balanced.task.dataset.balance_fraction, 1.)
            for key in ('policy', 'training', 'dataloader', 'val_dataloader', 'data_split'):
                self.assertEqual(OmegaConf.to_container(baseline[key]), OmegaConf.to_container(mixed[key]))
            self.assertEqual(mixed.task.dataset.dataset, baseline.task.dataset)
            focus = OmegaConf.load(folder / 'insert_focus/launch_config/config.yaml')
            self.assertEqual(focus.task.dataset.dataset, baseline.task.dataset)
            self.assertEqual(focus.task.dataset.focus_fraction,.1)
            for key in ('policy', 'training', 'dataloader', 'val_dataloader', 'data_split'):
                self.assertEqual(OmegaConf.to_container(baseline[key]), OmegaConf.to_container(focus[key]))
            self.assertTrue(balanced.task.dataset.balance_phases)
            self.assertFalse(balanced.policy.fixed_phase_prior_params.enabled)
            self.assertEqual(balanced.policy.history_training_mode, 'aligned')
            self.assertTrue(balanced.policy.action_group_history_params.enabled)
            checkpoint = folder / 'balanced/checkpoints/latest.ckpt'
            checkpoint.parent.mkdir()
            torch.save({'test_only': True}, checkpoint)
            result = command('balanced', resume=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            resumed = OmegaConf.load(folder / 'balanced/resume_config/config.yaml')
            self.assertTrue(resumed.training.resume)
            self.assertEqual(pathlib.Path(resumed.training.resume_from_path), checkpoint.resolve())
            self.assertNotEqual(command('balanced', resume=True, seed=43).returncode, 0)
            mixed_checkpoint = folder / 'mixed/checkpoints/latest.ckpt'
            mixed_checkpoint.parent.mkdir()
            torch.save({'test_only': True}, mixed_checkpoint)
            self.assertEqual(command('mixed', resume=True).returncode, 0)
            self.assertNotEqual(command('mixed', resume=True, **{'balance-fraction': .2}).returncode, 0)
            result = command('insert_focus', output=folder/'focus_trainonly', **{'train-only': True})
            self.assertEqual(result.returncode,0,result.stderr)
            train_only = OmegaConf.load(folder/'focus_trainonly/launch_config/config.yaml')
            self.assertIsNone(train_only.training.rollout_every)
            self.assertEqual(train_only.policy,focus.policy)


if __name__ == '__main__':
    unittest.main()
