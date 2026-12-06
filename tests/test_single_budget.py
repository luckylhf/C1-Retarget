import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import pytest

from C1_frax import cascade, cli, smplx_cli


def bvh_options(tmp_path):
    source = tmp_path / 'input.bvh'
    source.write_text('synthetic input')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'cases': [{
        'id': 'motion', 'input': source.name, 'source': 'mocap', 'input_sha256': cli.sha(source),
    }]}))
    started = time.monotonic() - 20
    return SimpleNamespace(manifest=manifest, output=tmp_path / 'result',
                           iterations=1, initial_iterations=1, single_pipeline=True,
                           budget=30, run_started=started, deadline=started + 30)


def test_expired_bvh_budget_does_not_start_worker(tmp_path):
    args = bvh_options(tmp_path)
    args.deadline = time.monotonic() - 1

    def worker_factory():
        pytest.fail('started a worker after the conversion deadline')

    record, = cascade.run(args, worker_factory)
    assert record['status'] == 'budget_exhausted'
    assert record['attempts'] == []
    assert json.loads((args.output / 'batch.json').read_text())['status'] == 'budget_exhausted'


def test_last_bvh_attempt_timeout_exhausts_total_budget(tmp_path):
    args = bvh_options(tmp_path)

    class TimedOutWorker:
        closed = False

        def run(self, job, timeout):
            assert 0 < timeout <= 10
            stage = Path(job['arguments']['output'])
            stage.mkdir()
            (stage / 'training.npz').write_bytes(b'incomplete')
            return {'status': 'timeout'}

        def close(self):
            self.closed = True

    worker = TimedOutWorker()
    record, = cascade.run(args, lambda: worker)
    assert worker.closed
    assert record['status'] == 'budget_exhausted'
    assert record['attempts'][0]['status'] == 'timeout'
    assert not (args.output / 'frax/training.npz').exists()
    assert json.loads((args.output / 'batch.json').read_text())['status'] == 'budget_exhausted'


def test_smplx_preprocessing_timeout_is_budget_exhaustion(tmp_path, monkeypatch):
    started = time.monotonic() - 20
    args = SimpleNamespace(output=tmp_path / 'result', budget=30,
                           run_started=started, deadline=started + 30)

    def prepare(_args, directory, timeout):
        assert 0 < timeout <= 10
        partial = directory / 'input/human.npz'
        partial.parent.mkdir()
        partial.write_bytes(b'incomplete')
        raise subprocess.TimeoutExpired('smplx', timeout)

    def worker_factory():
        pytest.fail('started a solver worker after the SMPL-X preparation deadline')

    monkeypatch.setattr(smplx_cli, 'prepare', prepare)
    record = smplx_cli.single_auto(args, worker_factory)
    assert record['status'] == 'budget_exhausted'
    assert record['training_npz'] is None
    assert not (args.output / 'input/human.npz').exists()
    assert json.loads((args.output / 'run.json').read_text())['status'] == 'budget_exhausted'


def test_single_timeout_recovers_verified_publication(tmp_path):
    source_hash = 'input-fingerprint'
    cli.atomic_json(tmp_path / 'quality.json', dict(status='accepted', flags=[], input_sha256=source_hash))
    for name in ('motion.npz', 'motion.pkl', 'training.npz'):
        (tmp_path / name).write_text(name)
    files = {path.name: cli.sha(path) for path in tmp_path.iterdir()}
    cli.atomic_json(tmp_path / 'run.json', dict(status='complete', quality='accepted', flags=[], files=files,
                    acceptance_policy='common_pose_geometry_v1', training_npz='training.npz', fingerprint='run'))
    job = dict(arguments={'output': str(tmp_path)}, input_sha256=source_hash)

    recovery = cascade.timed_out_worker_result(job, 2)
    assert recovery['status'] == 'complete'
    assert cascade.accepted_artifact(tmp_path, recovery)['training_sha256'] == files['training.npz']
    (tmp_path / 'training.npz').write_text('corrupt')
    assert cascade.timed_out_worker_result(job, 2)['status'] == 'timeout'
