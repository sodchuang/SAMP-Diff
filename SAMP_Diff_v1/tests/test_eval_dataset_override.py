"""Check the real CLI override assembly without loading simulation libraries."""
import ast
import pathlib
import unittest


class DatasetOverrideTests(unittest.TestCase):
    def test_override_reaches_runner_and_is_optional(self):
        source = pathlib.Path(__file__).resolve().parents[1] / 'eval.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        self.assertIn('dataset_path', [a.arg for a in main.args.args])
        override = next(n for n in ast.walk(main) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'runner_overrides' for t in n.targets))
        keys = [ast.literal_eval(k) for k in override.value.keys]
        self.assertIn('dataset_path', keys)
        for path in (None, '/home/user/local_absolute.hdf5'):
            namespace = dict(dataset_path=path, n_envs=None, n_test=None, n_train=None,
                             n_test_vis=None, n_train_vis=None, test_start_seed=None)
            exec(compile(ast.Module(body=[override], type_ignores=[]), str(source), 'exec'), namespace)
            self.assertEqual(namespace['runner_overrides']['dataset_path'], path)
        option = next(d for d in main.decorator_list if isinstance(d, ast.Call)
                      and any(isinstance(a, ast.Constant) and a.value == '--dataset-path' for a in d.args))
        self.assertTrue(any(k.arg == 'default' and isinstance(k.value, ast.Constant)
                            and k.value.value is None for k in option.keywords))


if __name__ == '__main__':
    unittest.main()
