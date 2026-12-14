"""Exercise actual baseline policy method bodies with small CPU stand-ins."""
import ast
import pathlib
import types
import unittest
from typing import Dict
import torch


class ActionAlignmentTests(unittest.TestCase):
    def methods(self):
        source = pathlib.Path(__file__).resolve().parents[1]/'diffusion_policy/policy/samp_lowdim_policy.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SampLowdimPolicy')
        nodes = [n for n in cls.body if isinstance(n,ast.FunctionDef)
                 and n.name in ('_build_training_history_prior','_shift_history','predict_action')]
        for node in nodes: node.decorator_list=[]
        scope = dict(torch=torch,Dict=Dict)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)
        return scope

    def test_advance8_matches_training_overlap_and_held_tail(self):
        methods = self.methods()
        groups = {'xyz':dict(indices=[0,1,2],use_history=True),
                  'rotation':dict(indices=list(range(3,9)),use_history=True),
                  'gripper':dict(indices=[9],use_history=False)}
        policy = types.SimpleNamespace(history_training_mode='aligned',n_action_steps=8,
            action_dim=10,action_group_history_params={'shift':8},_history_groups=lambda:groups)
        trajectory = torch.arange(16.).reshape(1,16,1).expand(1,16,10).clone()
        teacher = methods['_build_training_history_prior'](policy,trajectory)
        previous = trajectory-8
        advanced = methods['_shift_history'](previous,8)
        torch.testing.assert_close(teacher[:,:,:9],advanced[:,:,:9])
        torch.testing.assert_close(teacher[:,:,9],trajectory[:,:,9])  # overwritten with fresh source later

    def test_actual_prediction_executes_oa_window1_to9(self):
        methods = self.methods()
        plan = torch.arange(2*16*10.).reshape(2,16,10)
        normalizer = types.SimpleNamespace(normalize=lambda x:x,unnormalize=lambda x:x)
        policy = types.SimpleNamespace(normalizer={'obs':normalizer,'action':normalizer},
            n_obs_steps=2,n_action_steps=8,obs_dim=53,action_dim=10,
            fixed_phase_prior=None,toolhang_xyz_gate=None,flow_matcher=None,num_inference_steps=6,
            pred_action_steps_only=False,oa_step_convention=True,
            samp_net=types.SimpleNamespace(eval=lambda:None,sample=lambda **kwargs:plan),
            _build_history_prior=lambda **kwargs:(None,None,[]),
            _update_history_buffers=lambda *args:None,_apply_gripper_timing=lambda x:x,
            _gripper_timing_cfg=lambda:None)
        result = methods['predict_action'](policy,{'obs':torch.zeros(2,2,53)})
        torch.testing.assert_close(result['action'],plan[:,1:9])
        self.assertEqual(tuple(result['action'].shape),(2,8,10))


if __name__=='__main__': unittest.main()
