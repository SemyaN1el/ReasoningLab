import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load, save

from reasoninglab.grpo_checkpoint import GRPOCheckpoint


def make_optimizer():
    weight = torch.nn.Parameter(torch.tensor([0.3, -0.5], dtype=torch.float32, device='cpu'))
    return weight, torch.optim.AdamW([weight], lr=0.02)


def update(weight, optimizer, target):
    optimizer.zero_grad(set_to_none=True)
    loss = (weight - target).square().mean()
    loss.backward()
    optimizer.step()
    return {'target': target, 'loss': loss.item()}


def adapter_bytes(weight):
    return save({'weight': weight.detach()})


class GRPOCheckpointTest(unittest.TestCase):
    def setUp(self):
        root = Path.cwd().resolve()
        scratch = TemporaryDirectory(prefix='grpo-checkpoint-test-', dir=root)
        self.directory = Path(scratch.name).resolve()
        self.assertEqual(self.directory.parent, root)
        self.addCleanup(scratch.cleanup)
        self.path = self.directory / 'checkpoint.sqlite3'
        self.config = {'rollout_seeds': [2027, 2028, 2029], 'learning_rate': 0.02}

    def test_resume_matches_uninterrupted_updates(self):
        expected_weight, expected_optimizer = make_optimizer()
        expected_rows = [update(expected_weight, expected_optimizer, target) for target in (0.2, 0.4, 0.6)]

        weight, optimizer = make_optimizer()
        snapshot = self.directory / 'snapshot.json'
        with closing(GRPOCheckpoint(self.path, self.config, resume=False)) as checkpoint:
            first = update(weight, optimizer, 0.2)
            first_adapter = adapter_bytes(weight)
            checkpoint.save([first], first_adapter, optimizer, {'optimizer_steps': 1})
            checkpoint.write_report(snapshot, {'optimizer_steps': 1}, status='paused')
            update(weight, optimizer, 0.4)

        weight, optimizer = make_optimizer()
        with closing(GRPOCheckpoint(self.path, self.config, resume=True)) as checkpoint:
            self.assertEqual(checkpoint.position, 1)
            adapter, progress = checkpoint.restore(optimizer)
            self.assertEqual(progress, {'optimizer_steps': 1})
            with torch.no_grad():
                weight.copy_(load(adapter)['weight'])
            remaining = [update(weight, optimizer, target) for target in (0.4, 0.6)]
            checkpoint.save(remaining, adapter_bytes(weight), optimizer, {'optimizer_steps': 3})
            self.assertEqual(checkpoint.adapter(1), first_adapter)
            self.assertEqual(checkpoint.position, 3)
            self.assertEqual(list(checkpoint.rounds()), expected_rows)
            checkpoint.write_report(self.directory / 'run.json', {'optimizer_steps': 3})

        torch.testing.assert_close(weight, expected_weight, atol=0, rtol=0)
        torch.testing.assert_close(optimizer.state_dict(), expected_optimizer.state_dict(), atol=0, rtol=0)
        paused = json.loads(snapshot.read_text(encoding='utf-8'))
        self.assertEqual(paused, {
            'config': self.config, 'status': 'paused', 'rounds': expected_rows[:1], 'summary': {'optimizer_steps': 1},
        })
        report = json.loads((self.directory / 'run.json').read_text(encoding='utf-8'))
        self.assertEqual(report, {
            'config': self.config, 'status': 'completed', 'rounds': expected_rows, 'summary': {'optimizer_steps': 3},
        })

    def test_incomplete_checkpoint_rolls_back_its_rows(self):
        weight, optimizer = make_optimizer()
        with closing(GRPOCheckpoint(self.path, self.config, resume=False)) as checkpoint:
            checkpoint.save([], adapter_bytes(weight), optimizer, {'optimizer_steps': 0})
            with self.assertRaises(ValueError):
                checkpoint.save([{'target': 0.2}, {'loss': float('nan')}], adapter_bytes(weight), optimizer, {})
            self.assertEqual(list(checkpoint.rounds()), [])
            self.assertEqual(checkpoint.position, 0)

        with closing(GRPOCheckpoint(self.path, self.config, resume=True)) as checkpoint:
            self.assertEqual(checkpoint.position, 0)
            self.assertEqual(list(checkpoint.rounds()), [])

    def test_rejects_another_writer_and_changed_config(self):
        with closing(GRPOCheckpoint(self.path, self.config, resume=False)):
            with self.assertRaisesRegex(sqlite3.OperationalError, 'locked'):
                GRPOCheckpoint(self.path, self.config, resume=True)
        with self.assertRaisesRegex(ValueError, 'Конфигурация'):
            GRPOCheckpoint(self.path, self.config | {'learning_rate': 0.03}, resume=True)
