import ast
import importlib.util
import json
import pathlib
import tempfile
import unittest
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from diffusion_policy.common.insertion_windows import insertion_window, execution_context, InsertionFocusedSampler
from diffusion_policy.dataset.insertion_focused_dataset import InsertionFocusedDataset

spec = importlib.util.spec_from_file_location('native_audit', ROOT/'scripts/prepare_toolhang_insertion_windows.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class FocusTests(unittest.TestCase):
    def test_event_is_stable_and_contains_approach(self):
        flags = [False]*5+[True]*2+[False]*93+[True]*20
        result = insertion_window(flags)
        self.assertEqual(result, dict(start=4, end=120, anchor=100))
        self.assertIsNone(insertion_window([False]*20+[True]*4))
        with self.assertRaises(ValueError):
            insertion_window(flags, hold=0)

    def test_execution_alignment_and_episode_boundaries(self):
        self.assertEqual(execution_context([0,15,1,16], [20,40], 2,8), (0,0,8,True))
        self.assertEqual(execution_context([20,35,1,16], [20,40], 2,8), (1,0,8,True))
        self.assertFalse(execution_context([14,20,0,6], [20,40], 2,8)[-1])
        with self.assertRaises(ValueError):
            execution_context([19,23,0,4], [20,40], 2,8)

    def test_sampling_mass_length_and_epoch_resume(self):
        mask = [False]*9000+[True]*1000
        sampler = InsertionFocusedSampler(mask, .1, 42)
        draw = list(sampler)
        self.assertEqual(len(draw), 10000)
        self.assertGreaterEqual(len(set(draw)), 9000)
        mass = sum(mask[i] for i in draw)/len(draw)
        self.assertTrue(.175 < mass < .205)  # expected .9*.1+.1=.19
        sampler.set_epoch(8)
        restored = InsertionFocusedSampler(mask,.1,42)
        restored.set_epoch(8)
        self.assertEqual(list(sampler), list(restored))
        with self.assertRaises(ValueError):
            InsertionFocusedSampler([False]*10)

    def test_native_audit_loader_and_distribution_report(self):
        # Real SequenceSampler implementation, without optional numba import.
        tree = ast.parse((ROOT/'diffusion_policy/common/sampler.py').read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))
                 and n.name in ('create_indices','SequenceSampler')]
        for node in nodes:
            node.decorator_list = []
        namespace = {'np':np, 'Optional':__import__('typing').Optional, 'ReplayBuffer':object}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'<real SequenceSampler>','exec'),namespace)
        with tempfile.TemporaryDirectory() as temporary:
            path = pathlib.Path(temporary)
            dataset_path, manifest_path = path/'data.hdf5', path/'windows.json'
            rows = []
            with h5py.File(dataset_path,'w') as f:
                for episode, length in enumerate((180,200)):
                    row = f.create_group(f'data/demo_{episode}')
                    states = np.column_stack((np.full(length,episode),np.arange(length)))
                    actions = np.zeros((length,7),np.float32)
                    row['states'], row['actions'] = states, actions
                    obj = np.tile(np.arange(length)[:,None]*.02,(1,4))
                    pos = np.tile(np.arange(length)[:,None]*.02,(1,3))
                    quat = np.tile([0,0,0,1.],(length,1))
                    grip = np.zeros((length,2))
                    for key,value in dict(object=obj,robot0_eef_pos=pos,
                                          robot0_eef_quat=quat,robot0_gripper_qpos=grip).items():
                        row[f'obs/{key}'] = value
                    rows.append(dict(object=obj,robot0_eef_pos=pos,
                                     robot0_eef_quat=quat,robot0_gripper_qpos=grip))
            class FakeEnv:
                env = None
                def __init__(self, bad=False):
                    self.env,self.episode,self.index,self.bad = self,0,0,bad
                def reset(self): pass
                def reset_to(self,state): self.episode,self.index = map(int,state['states'])
                def get_observation(self): return {k:v[self.index] for k,v in rows[self.episode].items()}
                def _check_frame_assembled(self): return self.index >= (100,115)[self.episode]
                def step(self,action): self.index += 0 if self.bad else 1
            report = audit.audit_dataset(dataset_path,FakeEnv())
            self.assertTrue(report['verification']['passed'])
            failed = audit.audit_dataset(dataset_path,FakeEnv(bad=True))
            self.assertFalse(failed['verification']['passed'])
            manifest_path.write_text(json.dumps(report))
            class Buffer(dict):
                episode_ends = np.array([180,380])
            buffer = Buffer(action=np.arange(380*10,dtype=np.float32).reshape(380,10),
                            obs=np.arange(380*4,dtype=np.float32).reshape(380,4))
            class Base:
                replay_buffer = buffer
                sampler = namespace['SequenceSampler'](buffer,16,pad_before=1,pad_after=7,
                                                       episode_mask=np.array([True,False]))
                def __len__(self): return len(self.sampler)
                def __getitem__(self,i): return {k:torch.from_numpy(v.copy()) for k,v in self.sampler.sample_sequence(i).items()}
                def get_validation_dataset(self):
                    result = Base()
                    result.sampler = namespace['SequenceSampler'](buffer,16,pad_before=1,pad_after=7,
                                                                  episode_mask=np.array([False,True]))
                    return result
                def get_normalizer(self,**kwargs): return 'unchanged'
                def get_all_actions(self): return buffer['action']
            base = Base()
            wrapper = InsertionFocusedDataset(base,dataset_path,manifest_path,2,audit_dir=path/'audit')
            sampler = wrapper.get_training_sampler()
            self.assertEqual(len(sampler),len(base))
            self.assertEqual(wrapper.get_normalizer(),'unchanged')
            self.assertIsNone(wrapper.get_validation_dataset().get_training_sampler())
            # Supplement comes only from train episode0, with real full execution.
            for index in sampler.candidates.tolist():
                episode, start, end, real = execution_context(base.sampler.indices[index],buffer.episode_ends,2,8)
                self.assertEqual(episode,0)
                self.assertTrue(real and 4 <= start < end <= 126)
            batch = next(iter(DataLoader(wrapper,batch_size=4,sampler=sampler,num_workers=0)))
            self.assertEqual(tuple(batch['action'].shape),(4,16,10))
            self.assertTrue(torch.isfinite(batch['action']).all())
            for i in (0,10,len(base)-1):
                torch.testing.assert_close(wrapper[i]['action'],base[i]['action'])
            statistics = json.loads((path/'audit/sampling_audit.json').read_text())
            self.assertGreater(len(statistics['examples']),0)
            self.assertTrue(all((path/'audit'/r['file']).is_file() for r in statistics['examples']))
            with h5py.File(dataset_path,'r+') as f:
                f['data/demo_0/actions'][0,0] = 2
            with self.assertRaises(ValueError):
                InsertionFocusedDataset(base,dataset_path,manifest_path,2)


if __name__ == '__main__': unittest.main()
