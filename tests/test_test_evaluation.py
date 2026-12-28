"""Exercise the compact notebook's runner without network access or real test data."""
import argparse
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vigoemotions_classifications.paper_s1 import trainer
from vigoemotions_classifications.paper_s1.preprocessing import REFERENCE_REVISION

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('test_suite_runner', ROOT / 'scripts/evaluate_test_suite.py')
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


class TestEvaluationSuite(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        original_path = sys.path[:]
        self.addCleanup(lambda: setattr(sys, 'path', original_path))
        self.root = Path(self.temp.name)
        self.inputs = self.root / 'inputs'
        self.workspace = self.root / 'workspace'
        self.repo = self.workspace / 'source'
        self.data = self.inputs / 'data'
        self.out = self.root / 'results'
        self.repo.mkdir(parents=True)
        self.data.mkdir(parents=True)
        (self.repo / 'fixture.py').write_text('training source\n')
        (self.repo / 'uv.lock').write_text('fixture lock\n')
        self.mapping = {f'label_{i}': i for i in range(28)}
        suite.write_json(self.data / 'label_mapping.json', self.mapping)
        self.truth = [{'id': f'example-{i}', 'labels': [int((i+j) % 3 == 0) for j in range(28)],
                       'model_text': 'synthetic text'} for i in range(4)]
        for split in ('train', 'validation', 'test'):
            (self.data / f'{split}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in self.truth))
        self.manifest = {'scenario': 1, 'reference_revision': REFERENCE_REVISION,
                         'splits': {split: {'rows': 4} for split in ('train', 'validation', 'test')},
                         'files_sha256': {p.name: suite.file_sha256(p) for p in self.data.iterdir()}}
        suite.write_json(self.data / 'manifest.json', self.manifest)
        trainer.set_seed(42)
        for model in suite.SPECS:
            self.make_run(model)
        self.args = argparse.Namespace(data_dir=self.data, input_root=self.inputs, workspace=self.workspace,
                                       output_dir=self.out, seed=42, device='cpu', run=[])

    def make_run(self, model):
        name = model['name']
        run = self.inputs / name / model.get('preferred_run_basename', 'run')
        run.mkdir(parents=True)
        config = {k: v for k, v in model.items()
                  if k not in ('name', 'title', 'role', 'preferred_run_basename')}
        config.update(seed=42, threshold=0.5, epochs=12, num_labels=28, max_length=200)
        (run / 'best_model.pt').write_bytes(('synthetic checkpoint ' + name).encode())
        (run / 'git_commit.txt').write_text('a' * 40 + '\n')
        suite.write_json(run / 'data_manifest.json', self.manifest)
        suite.write_json(run / 'label_mapping.json', self.mapping)
        suite.write_json(run / 'pos_weight.json', {'values': [1.] * 28})
        suite.write_json(run / 'validation_metrics.json', {'split': 'validation', 'threshold': 0.5,
                         'best_epoch': 10, 'macro_f1': 0.6, 'micro_f1': 0.7})
        suite.write_json(run / 'history.json', [{'epoch': 9, 'macro_f1': 0.5}, {'epoch': 10, 'macro_f1': 0.6}])
        suite.write_json(run / 'code_sha256.json', {'fixture.py': suite.file_sha256(self.repo / 'fixture.py')})
        suite.write_json(run / 'environment.json', {'reproducibility': trainer.reproducibility_settings()})
        repo_files = {}
        if config['model_type'] != 'linear':
            config.update(embeddings_path='label_embeddings.pt', descriptions_path='descriptions.csv',
                          sources_path='embedding_sources.md')
            (run / 'label_embeddings.pt').write_bytes(b'synthetic embeddings')
            suite.write_json(run / 'embedding_provenance.json',
                             {'artifact_sha256': suite.file_sha256(run / 'label_embeddings.pt')})
            for filename in ('descriptions.csv', 'embedding_sources.md'):
                (run / filename).write_text('fixture source\n')
                (self.repo / filename).write_text('fixture source\n')
                repo_files[filename] = {'path': filename, 'sha256': suite.file_sha256(run / filename)}
        if config['model_type'] == 'correlation_semantic':
            config.update(correlation_path='label_correlation.pt', correlation_sources_path='correlation_sources.md')
            (run / 'label_correlation.pt').write_bytes(b'synthetic train-only correlation')
            suite.write_json(run / 'correlation_provenance.json',
                             {'artifact_sha256': suite.file_sha256(run / 'label_correlation.pt')})
            (self.repo / 'correlation_sources.md').write_text('fixture graph source\n')
            repo_files['correlation_sources.md'] = {
                'path': 'correlation_sources.md', 'sha256': suite.file_sha256(self.repo / 'correlation_sources.md')}
        suite.write_json(run / 'config.json', config)
        if config['model_type'] == 'correlation_semantic':
            for filename in repo_files:
                (run / filename).unlink(missing_ok=True)
            suite.write_json(run / 'export_manifest.json', {
                'format_version': 1, 'repository_commit': 'a' * 40, 'repository_files': repo_files,
                'files': {p.name: {'sha256': suite.file_sha256(p)} for p in run.iterdir()}})

    def prepare(self):
        with patch.object(suite.subprocess, 'run') as commands, \
                patch.object(suite, 'run_worker', side_effect=lambda action, workspace: suite.preflight(workspace)), \
                redirect_stdout(io.StringIO()):
            suite.prepare(self.args)
        return commands

    def fake_evaluate(self, run, data, *, device, output_dir):
        output_dir.mkdir()
        labels = np.array([row['labels'] for row in self.truth])
        suite.write_json(output_dir / 'checkpoint.json', {'sha256': suite.file_sha256(run / 'best_model.pt')})
        return trainer.save_evaluation(output_dir, 'test', 0.3, labels, labels * 0.7 + 0.1,
                                       [row['id'] for row in self.truth], self.mapping, 10)

    def evaluate(self):
        with patch.object(suite, 'run_worker', side_effect=lambda action, workspace, model: suite.evaluate_one(workspace, model)), \
                patch.object(trainer, 'evaluate_saved', side_effect=self.fake_evaluate) as evaluator, \
                redirect_stdout(io.StringIO()):
            suite.evaluate(self.workspace)
        return evaluator

    def test_full_suite_restores_exports_and_outputs_results_only(self):
        commands = self.prepare()
        self.assertTrue(any(call.args[0] == ['git', 'fetch', '--depth', '1', 'origin', 'a' * 40]
                            for call in commands.call_args_list))
        self.assertFalse(self.out.exists())
        report = suite.read_json(self.workspace / 'prepared_runs.json')
        self.assertEqual(len(report['runs']), 7)
        for row in report['runs']:
            if row['model_type'] == 'correlation_semantic':
                self.assertTrue(Path(row['evaluation_run']).is_relative_to(self.workspace / 'restored'))
                self.assertTrue((Path(row['evaluation_run']) / 'correlation_sources.md').is_file())
        evaluator = self.evaluate()
        self.assertEqual(evaluator.call_count, 7)
        with redirect_stdout(io.StringIO()):
            suite.summarize(self.out)
        import pandas as pd
        self.assertEqual(len(pd.read_csv(self.out / 'test_comparison.csv')), 7)
        self.assertEqual(len(pd.read_csv(self.out / 'main_comparison.csv')), 3)
        self.assertEqual(len(pd.read_csv(self.out / 'ablation_comparison.csv')), 6)
        self.assertEqual(len(pd.read_csv(self.out / 'per_label_test_comparison.csv')), 196)
        self.assertTrue((self.out / 'validation_test_comparison.png').is_file())
        self.assertFalse(any(p.suffix in ('.py', '.pt', '.zip') or p.name in ('uv.lock', 'config.json')
                             for p in self.out.rglob('*') if p.is_file()))
        with self.assertRaises(FileExistsError):
            suite.evaluate(self.workspace)

    def test_discovery_requires_explicit_choice_between_different_runs(self):
        original = self.inputs / 'e2/run'
        second = self.inputs / 'e2_second/run'
        shutil.copytree(original, second)
        (second / 'best_model.pt').write_bytes(b'another checkpoint')
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'nhiều run khác nhau'):
                suite.discover_runs(self.inputs)
            selected = suite.discover_runs(self.inputs, {'e2': original})
        self.assertEqual(next(row['source_run'] for row in selected if row['name'] == 'e2'), str(original))

    def test_input_tampering_and_misaligned_prediction_ids_are_rejected(self):
        self.prepare()
        checkpoint = self.inputs / 'e1/run/best_model.pt'
        content = checkpoint.read_bytes()
        checkpoint.write_bytes(b'changed after preflight')
        with self.assertRaisesRegex(ValueError, 'Input thay đổi'):
            suite.evaluate_one(self.workspace, 'e1')
        checkpoint.write_bytes(content)
        self.evaluate()
        predictions = self.out / 'e1/test_predictions.jsonl'
        rows = [json.loads(line) for line in predictions.read_text().splitlines()]
        rows[0]['id'] = 'wrong-id'
        predictions.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        with self.assertRaisesRegex(ValueError, 'không khớp'):
            suite.summarize(self.out)

    def test_worker_uses_pinned_environment_and_external_runner(self):
        with patch.object(suite.subprocess, 'run') as launch:
            suite.run_worker('evaluate', self.workspace, model='e2')
        command = launch.call_args.args[0]
        self.assertEqual(command[0], str(self.workspace / '.venv/bin/python'))
        self.assertEqual(command[2], str(suite.SCRIPT))
        self.assertEqual(launch.call_args.kwargs['cwd'], self.repo)
        self.assertEqual(launch.call_args.kwargs['env']['HF_HOME'], str(self.workspace / 'cache/huggingface'))


if __name__ == '__main__':
    unittest.main()
