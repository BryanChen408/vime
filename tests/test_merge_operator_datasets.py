"""CPU checks for merged dataset case loaders; never touch an accelerator."""
import ast
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
from merge_operator_datasets import drkernel_cases, select_cases, wrap_source

NUM_GPUS = 0
DR = '''import torch
from torch import nn
class Model(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.features = features
    def forward(self, x):
        return x + 1
batch_size = 16
features = 8
def get_inputs():
    return [torch.randn(batch_size, features)]
def get_init_inputs():
    return [features]
'''
CANN = '''import torch
import json
import os
class Model(torch.nn.Module):
    def forward(self, x):
        return x.abs()
def get_input_groups():
    with open(os.path.join(os.path.dirname(__file__), 'example.json')) as f:
        return [[torch.randn(json.loads(line)['inputs'][0]['shape'])] for line in f if line.strip()]
def get_init_inputs():
    return []
'''


def load(source, directory, cases):
    # Match the judge's rename-to-model.py behavior.
    path = Path(directory) / "model.py"
    path.write_text(source)
    (Path(directory) / 'example.json').write_text(''.join(json.dumps(c)+'\n' for c in cases))
    spec = importlib.util.spec_from_file_location("case_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DatasetTests(unittest.TestCase):
    def test_dr_five_shapes_keep_model_and_initializer(self):
        cases = drkernel_cases(DR)
        modified = wrap_source(DR, 'example', cases, 'drkernel')
        original_nodes = ast.parse(DR.replace('get_inputs', '_make_case_inputs')).body
        self.assertEqual([ast.dump(n) for n in ast.parse(modified).body[:len(original_nodes)]],
                         [ast.dump(n) for n in original_nodes])
        with tempfile.TemporaryDirectory() as directory:
            module = load(modified, directory, cases)
            self.assertFalse(hasattr(module, 'get_inputs'))
            before = torch.random.get_rng_state().clone()
            groups = module.get_input_groups()
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            self.assertEqual([list(g[0].shape) for g in groups], [[4, 8], [8, 8], [12, 8], [15, 8], [16, 8]])
            self.assertEqual(module.batch_size, 16)
            self.assertEqual(module.get_init_inputs(), [8])
            for group, again in zip(groups, module.get_input_groups()):
                self.assertTrue(torch.equal(group[0], again[0]))
                self.assertTrue(torch.equal(module.Model(8)(group[0]), group[0] + 1))

    def test_constructor_dependent_batch_size_is_not_varied(self):
        source = DR.replace('return [features]', 'return [batch_size]')
        cases = drkernel_cases(source)
        self.assertTrue(all(not c['globals'] for c in cases))
        self.assertEqual(len({c['seed'] for c in cases}), 5)

    def test_cann_trim_and_fill_with_reproducible_inputs(self):
        for count in (2, 5, 12):
            cases = select_cases([{'inputs': [{'type': 'tensor', 'dtype': 'float32', 'shape': [i+2]}]}
                                  for i in range(count)])
            self.assertEqual(len(cases), 5)
            with tempfile.TemporaryDirectory() as directory:
                module = load(wrap_source(CANN, 'example', cases, 'cannops'), directory, cases)
                groups = module.get_input_groups()
                self.assertEqual(len(groups), 5)
                for group, case in zip(groups, cases):
                    self.assertEqual(list(group[0].shape), case['inputs'][0]['shape'])
                if count == 2:
                    self.assertFalse(torch.equal(groups[0][0], groups[2][0]))

    def test_sidecar_is_used_and_wrong_count_fails(self):
        cases = drkernel_cases(DR)
        with tempfile.TemporaryDirectory() as directory:
            module = load(wrap_source(DR, 'example', cases, 'drkernel'), directory, cases)
            path = Path(directory) / 'example.json'
            cases[0]['globals']['batch_size'] = 3
            cases[0]['inputs'][0]['shape'][0] = 3
            path.write_text(''.join(json.dumps(c)+'\n' for c in cases))
            self.assertEqual(module.get_input_groups()[0][0].shape[0], 3)
            path.write_text(json.dumps(cases[0])+'\n')
            with self.assertRaisesRegex(ValueError, 'exactly five'):
                module.get_input_groups()
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                module.get_input_groups()

    def test_initializer_referencing_input_helper_still_works(self):
        source = DR.replace('return [features]', 'return [get_inputs()[0].size(1)]')
        cases = drkernel_cases(source)
        with tempfile.TemporaryDirectory() as directory:
            module = load(wrap_source(source, 'example', cases, 'drkernel'), directory, cases)
            self.assertFalse(hasattr(module, 'get_inputs'))
            self.assertEqual(module.get_init_inputs(), [8])
            self.assertEqual(len(module.get_input_groups()), 5)

    def test_init_literal_meta_fallback(self):
        source = DR.replace('return [features]', 'return [torch.tensor([8, 16]).tolist()]')
        cases = drkernel_cases(source)
        self.assertEqual(cases[0]['init_inputs'][0]['items'][0]['value'], 8)


if __name__ == '__main__':
    unittest.main()
