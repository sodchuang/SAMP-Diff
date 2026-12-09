import ast
import hashlib
import pathlib
import random
import tempfile
import unittest
import numpy as np
import torch


class EvalProvenanceTests(unittest.TestCase):
    def test_hash_and_policy_rng_are_recordable(self):
        source = pathlib.Path(__file__).resolve().parents[1]/'eval.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n,ast.FunctionDef)
                 and n.name in ('_checkpoint_fingerprint','_seed_eval')]
        namespace = dict(hashlib=hashlib,pathlib=pathlib,random=random,np=np,torch=torch)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),namespace)
        with tempfile.TemporaryDirectory() as temporary:
            path = pathlib.Path(temporary)/'epoch.ckpt'
            path.write_bytes(b'checkpoint test identity')
            value = namespace['_checkpoint_fingerprint'](path)
            self.assertEqual(value['sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(value['bytes'],len(path.read_bytes()))
        namespace['_seed_eval'](42)
        first = torch.randn(3)
        namespace['_seed_eval'](42)
        torch.testing.assert_close(first,torch.randn(3))
        self.assertIn('eval/policy_seed',source.read_text())
        self.assertIn('eval_config.yaml',source.read_text())


if __name__ == '__main__': unittest.main()
