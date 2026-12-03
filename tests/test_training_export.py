import json
import pickle
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from C1_frax import cli, memory_pool_batch
from C1_frax.cascade import accepted_artifact
from C1_frax.managed_batch import finish
from C1_frax.robot_profile import MODEL_XML
from C1_frax.v8 import convert as solver
from test_specialist_cascade import neutral_clip


@pytest.mark.parametrize(('profile', 'pose_note', 'blocking', 'expected'), [
    ('refine', False, False, 'accepted'),
    ('refine', True, False, 'accepted_with_notes'),
    ('refine', True, True, 'review'),
    ('fast', True, False, 'review'),
])
def test_audited_training_output_and_batch_selection(tmp_path, monkeypatch, profile, pose_note, blocking, expected):
    folder = tmp_path / 'frax'
    source = tmp_path / 'input.bvh'
    source.write_text('fixture')
    source_hash = cli.sha(source)

    def solve_fixture(_source, output, **options):
        robot, _, pkl, motion, meta = neutral_clip(output.parent)
        robot.set(np.r_[motion['root_pos'][0], motion['dof_pos'][0]], np.eye(3))
        sole_z = min(np.min(side['hull'] @ robot.rot(side['foot'])[2] + robot.point(side['foot'])[2])
                     for side in robot.sides.values())
        motion['root_pos'][:, 2] += .0002 - sole_z
        motion['model_sha256'] = cli.sha(meta['model'])
        pkl.write_bytes(pickle.dumps(motion))
        np.savez_compressed(pkl.with_suffix('.npz'), **motion)
        diagnostic = pkl.with_suffix('.diagnostics.npz')
        with np.load(diagnostic, allow_pickle=False) as loaded:
            targets = dict(loaded)
        targets['root_target'][:] = motion['root_pos']
        if pose_note:
            targets['Left_hand_width'] *= -1
        np.savez_compressed(diagnostic, **targets)
        meta.update(profile=options['profile'], output_frames=len(motion['dof_pos']), frax=None,
                    input_sha256=source_hash, model_sha256=motion['model_sha256'])
        if blocking:
            meta['source_review'] = {'blocking_events': [{'frame': 1}]}
        cli.atomic_json(pkl.with_suffix('.json'), meta)
        return meta

    monkeypatch.setattr(solver, 'convert', solve_fixture)
    run = cli.convert(SimpleNamespace(input=source, output=folder, mode='v8', profile=profile,
                                      source='mocap', max_frames=None, iterations=1, initial_iterations=1))
    assert run['quality'] == expected
    attempt = dict(status='complete', quality=run['quality'], flags=run['flags'], result=run)
    training = folder / 'training.npz'
    if expected == 'review':
        assert not training.exists() and accepted_artifact(folder, attempt) is None
        return

    assert run['training_npz'] == 'training.npz'
    assert run['files']['training.npz'] == cli.sha(training)
    with np.load(folder / 'motion.npz', allow_pickle=False) as motion, np.load(training, allow_pickle=False) as exported:
        np.testing.assert_array_equal(exported['joint_pos'], motion['dof_pos'])
        np.testing.assert_array_equal(exported['body_quat_w'], motion['root_rot'][:, None, [3, 0, 1, 2]])
        assert str(exported['quality_status']) == expected
        assert list(exported['pose_notes']) == run['flags']
    record = {'attempts': []}
    finish(record, attempt, 'v8', folder, tmp_path)
    assert record['status'] == expected and record['training_npz'] == 'frax/training.npz'

    identity = json.loads((folder / 'identity.json').read_text())
    job = dict(profile=profile, assets=identity['assets'], input_sha256=source_hash)
    assert memory_pool_batch.publications(folder, job)['training']
    if pose_note:
        # An old complete result can be published without repeating the solver.
        pool = tmp_path / 'pool'
        legacy = pool / 'clip' / 'attempt_1' / 'frax'
        shutil.copytree(folder, legacy)
        motion_sha = cli.sha(legacy / 'motion.npz')
        (legacy / 'training.npz').unlink()
        run['training_npz'] = None
        del run['files']['training.npz']
        cli.atomic_json(legacy / 'run.json', run)
        assert memory_pool_batch.publications(legacy, job) is None
        snapshot = dict(total=16 * memory_pool_batch.GIB, available=13 * memory_pool_batch.GIB,
                        cgroup_headroom=13 * memory_pool_batch.GIB)
        monkeypatch.setattr(memory_pool_batch.resources, 'memory', lambda: snapshot)
        state, completed = memory_pool_batch.schedule([dict(job, key='clip', input=str(source))],
                                                      pool, 2., 1, snapshot)
        assert state == 'complete' and completed['clip']['training']
        entry, = json.loads((pool / 'accepted.json').read_text())['motions']
        assert entry['quality_status'] == expected
        assert entry['training_sha256'] == cli.sha(pool / entry['training_npz'])
        assert cli.sha(legacy / 'motion.npz') == motion_sha
        assert memory_pool_batch.publications(legacy, job)['training']
        with np.load(legacy / 'training.npz', allow_pickle=False) as exported:
            assert str(exported['quality_status']) == expected
            assert list(exported['pose_notes']) == run['flags']

        class CompletedWorker:
            def run(self, job, _timeout):
                shutil.copytree(folder, Path(job['arguments']['output']))
                completed = json.loads((folder / 'run.json').read_text())
                return dict(attempt, result=completed)

            def close(self):
                pass

        batch = tmp_path / 'selection'
        selected = cli.single_auto(SimpleNamespace(input=source, output=batch, source='mocap',
                                                  iterations=1, initial_iterations=1, profile=profile),
                                   CompletedWorker)
        assert selected['status'] == expected
        entry, = json.loads((batch / 'accepted.json').read_text())['motions']
        assert entry['quality_status'] == expected and entry['pose_notes'] == run['flags']
        assert entry['training_sha256'] == cli.sha(batch / entry['training_npz'])
