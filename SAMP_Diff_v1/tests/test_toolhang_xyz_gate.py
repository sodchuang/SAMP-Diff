"""V5 CPU contracts: production loader split, DCT, policy and launch config."""
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from omegaconf import OmegaConf
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffusion_policy.common.toolhang_xyz_gate import ToolHangXYZGate, calibrate_gate
from scripts import train_toolhang_slice_ablation as launcher


class XYZGateTests(unittest.TestCase):
    bounds = [[-.1, -.1, .9, .02], [.1, .1, 1.1, .04]]

    def test_no_future_and_width(self):
        gate = ToolHangXYZGate(self.bounds)
        obs = torch.zeros(3, 16, 53)
        obs[:, 1, 46] = 1.
        obs[:, 1, 51:] = torch.tensor([.015, -.015])
        obs[1, 1, 44] = .2
        obs[2, 1, 51:] = torch.tensor([.04, -.04])
        self.assertEqual(gate(obs, 2).tolist(), [True, False, False])
        obs[:, 2:] = float('nan')
        self.assertEqual(gate(obs, 2).tolist(), [True, False, False])
        with self.assertRaises(ValueError):
            gate(obs[:, :, :45], 2)
        with self.assertRaises(ValueError):
            ToolHangXYZGate([[0.] * 4] * 2)

    def test_launch_train_split_and_validation_isolation(self):
        # Exercise the real numpy sampler split, without optional JIT.
        numba = types.SimpleNamespace(jit=lambda **kwargs: lambda f: f)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, numba=numba):
            from diffusion_policy.common.sampler import get_val_mask
            folder = pathlib.Path(tmp)
            path = folder/'toolhang.hdf5'
            manifest = dict(schema_version=1, kind='toolhang_native_insertion_windows',
                            verification=dict(passed=True), demos={},
                            phase_source='native_frame_assembled_state_replay')
            val = get_val_mask(4, .02, 42)
            with h5py.File(path, 'w') as file:
                data = file.create_group('data')
                data.attrs['env_args'] = json.dumps(dict(env_name='ToolHang', env_kwargs={
                    'controller_configs': {'control_delta': False}}))
                for i in range(4):
                    key = f'demo_{i}'
                    demo = data.create_group(key)
                    demo['actions'] = np.zeros((180, 7))
                    demo['obs/object'] = np.zeros((180, 44))
                    demo['obs/robot0_eef_quat'] = np.zeros((180, 4))
                    demo['obs/robot0_gripper_qpos'] = np.zeros((180, 2))
                    pos = np.zeros((180, 3))
                    pos[52:100, 2] = 99. if val[i] else 1.
                    demo['obs/robot0_eef_pos'] = pos
                    manifest['demos'][key] = dict(length=180, window=dict(start=4,anchor=100,end=126))
                with self.assertRaises(ValueError):
                    calibrate_gate(data, manifest, np.zeros(4, dtype=bool))
            labels = folder/'labels.json'
            labels.write_text(json.dumps(manifest))
            def dry_run(variant, evaluate=False):
                out = folder/(variant + ('_eval' if evaluate else ''))
                args = ['train', '--dataset', str(path), '--manifest', str(labels),
                        '--output', str(out), '--variant', variant, '--dry-run']
                args.extend(['--n-test-vis', '0'] if evaluate else ['--train-only'])
                with patch.object(sys, 'argv', args):
                    launcher.main()
                return OmegaConf.load(out/'launch_config/config.yaml')
            control = dry_run('insert_focus')
            cfg = dry_run('insert_xyz_reset')
            self.assertEqual(cfg.toolhang_xyz_audit.train_demos, 3)
            self.assertAlmostEqual(cfg.policy.toolhang_xyz_bounds[1][2], 1.01, places=5)
            self.assertEqual(cfg.toolhang_xyz_audit.frame_audit.approach.rate, 1)
            self.assertEqual(cfg.toolhang_xyz_audit.frame_audit.later.rate, 0)
            self.assertEqual(cfg.task.dataset.dataset, control.task.dataset.dataset)
            self.assertEqual(cfg.task.dataset.focus_fraction, control.task.dataset.focus_fraction)
            self.assertEqual(cfg.training, control.training)
            self.assertFalse(cfg.training.resume)
            self.assertIsNone(cfg.training.rollout_every)
            with_eval = dry_run('insert_xyz_reset', evaluate=True)
            self.assertEqual(with_eval.training.rollout_every, 50)
            self.assertEqual(with_eval.task.env_runner.n_test_vis, 0)
            self.assertEqual(with_eval.task.env_runner.n_test, 50)
            self.assertEqual(with_eval.policy, cfg.policy)
            del cfg.policy.toolhang_xyz_bounds
            self.assertEqual(cfg.policy, control.policy)
            with self.assertRaises(FileExistsError):
                dry_run('insert_xyz_reset')

    def test_actual_policy_cold_warm_reset_and_training(self):
        # Zero transformer blocks and capture matcher inputs: test actual DCT
        # sources without installing diffusers/torchcfm or running a simulator.
        mocks = {k: types.ModuleType(k) for k in (
            'diffusers', 'diffusers.models', 'diffusers.models.attention',
            'torchcfm', 'torchcfm.conditional_flow_matching')}
        mocks['diffusers.models.attention'].BasicTransformerBlock = None
        mocks['torchcfm.conditional_flow_matching'].ConditionalFlowMatcher = lambda **kw: None
        with patch.dict(sys.modules, mocks):
            from diffusion_policy.policy.samp_lowdim_policy import SampLowdimPolicy
            args = dict(horizon=16, n_obs_steps=2, n_action_steps=8, obs_dim=53,
                        action_dim=10, oa_step_convention=True, mask=False, cold_start_prob=0.,
                        encoder_depth=0, decoder_depth=0, encoder_embed_dim=16, decoder_embed_dim=16,
                        history_training_mode='aligned', action_group_history_params=dict(
                            enabled=True, shift=8, groups={
                                'translation': dict(indices=[0,1,2]),
                                'rotation': dict(indices=list(range(3,9))),
                                'gripper': dict(indices=[9], use_history=False)}),
                        action_group_spectral_params={
                            'translation': dict(indices=[0,1,2], freq_split_high=8, sigma=.3, sigma_high=.2),
                            'rotation': dict(indices=list(range(3,9))), 'gripper': dict(indices=[9])})
            control = SampLowdimPolicy(**args)
            policy = SampLowdimPolicy(**args, toolhang_xyz_bounds=self.bounds)
            self.assertEqual(set(policy.state_dict()) - set(control.state_dict()),
                             {'toolhang_xyz_gate.limits'})
            with self.assertRaisesRegex(RuntimeError, 'toolhang_xyz_gate.limits'):
                control.load_state_dict(policy.state_dict(), strict=True)
            policy.load_state_dict(policy.state_dict(), strict=True)
            obs = torch.zeros(2, 16, 53)
            obs[:, 1, 46] = 1.
            obs[:, 1, 51:] = torch.tensor([.015, -.015])
            obs[1, 1, 44] = .2
            act = torch.randn(2, 16, 10)
            for model in (policy, control):
                model.normalizer.fit(dict(obs=torch.stack([torch.zeros(53), torch.ones(53)*4]),
                                          action=torch.stack([-torch.ones(10), torch.ones(10)])))
                model.flow_matcher.compute_loss = lambda start, **kw: (start, {})
                model.flow_matcher.sample = lambda start, **kw: start

            def sources(model, action):
                torch.manual_seed(11)
                return model.compute_loss(dict(obs=obs, action=action))
            base, result = sources(control, act), sources(policy, act)
            state = torch.get_rng_state()
            other = sources(policy, act + 2)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            torch.testing.assert_close(result[1], base[1], rtol=0, atol=0)
            torch.testing.assert_close(result[:, :, 3:], base[:, :, 3:], rtol=0, atol=0)
            self.assertFalse(torch.equal(result[0, :, :3], base[0, :, :3]))
            torch.testing.assert_close(result[0, :, :3], other[0, :, :3])
            self.assertFalse(torch.equal(result[1, :, :3], other[1, :, :3]))
            self.assertFalse(torch.equal(result[0, :, 3:9], other[0, :, 3:9]))
            torch.testing.assert_close(result[:, :, 9], other[:, :, 9])
            inputs = dict(obs=obs[:, :2])
            self.assertEqual(policy.predict_action(inputs)['insert_xyz_reset'].tolist(), [False,False])
            policy._update_history_buffers(torch.cat([act[:, 8:],act[:, :8]], dim=1), None)
            torch.manual_seed(11)
            warm = policy.predict_action(inputs)
            self.assertEqual(warm['insert_xyz_reset'].tolist(), [True,False])
            torch.testing.assert_close(warm['action_pred'], policy.samp_net.full_idct(result))
            self.assertEqual(tuple(warm['action'].shape), (2,8,10))
            policy.reset()
            self.assertFalse(policy.predict_action(inputs)['insert_xyz_reset'].any())


if __name__ == '__main__':
    unittest.main()
