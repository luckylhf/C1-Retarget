"""Batch entry points must select the intended scheduler and keep its options."""
import json
import sys
from unittest.mock import Mock

import pytest

from C1_frax import cli, managed_batch, memory_pool_batch, resources


@pytest.fixture
def invoke_batch(monkeypatch, tmp_path):
    manifest = tmp_path / 'manifest.json'
    output = tmp_path / 'outputs'
    pool = Mock(return_value=('complete', {}))

    def manage(args):
        args.output.mkdir(exist_ok=True)
        (args.output / 'batch.json').write_text(json.dumps({'status': 'complete'}))
        return []

    managed = Mock(side_effect=manage)
    monkeypatch.setattr(memory_pool_batch, 'run', pool)
    monkeypatch.setattr(managed_batch, 'run', managed)
    monkeypatch.setattr(resources, 'contain_linux', lambda args: None)

    def invoke(*options):
        monkeypatch.setattr(sys, 'argv', ['C1_frax', 'batch', str(manifest), str(output), *options])
        cli.main()

    return invoke, output, pool, managed


@pytest.mark.parametrize(
    ('options', 'mode', 'budget', 'audit_workers'),
    [
        ((), 'refine', None, 1),
        (('--mode', 'refine', '--repair-budget', 'unlimited', '--audit-workers', '2'),
         'refine', 'unlimited', 2),
    ],
)
def test_batch_defaults_to_pool_in_both_profiles(invoke_batch, options, mode, budget, audit_workers):
    invoke, _, pool, managed = invoke_batch
    invoke(*options)
    managed.assert_not_called()
    args = pool.call_args.args[0]
    assert (args.mode, args.repair_budget, args.audit_workers) == (mode, budget, audit_workers)
    assert args.ramp == 2.0


@pytest.mark.parametrize(
    'options',
    [
        ('--scheduler', 'managed'),
        ('--budget', '10'),
        ('--memory-target-percent', '90'),
        ('--mode', 'refine', '--refine-flow', 'B'),
    ],
)
def test_managed_options_preserve_the_managed_path(invoke_batch, options):
    invoke, _, pool, managed = invoke_batch
    invoke(*options)
    pool.assert_not_called()
    args = managed.call_args.args[0]
    assert args.worker_resident_gib == 2.75
    assert args.worker_peak_gib - args.worker_resident_gib == 2.75
    assert args.ramp == 2.0


@pytest.mark.parametrize('record', ['batch.json', 'pool_batch.json'])
def test_resume_uses_existing_batch_format(invoke_batch, record):
    invoke, output, pool, managed = invoke_batch
    output.mkdir()
    (output / record).write_text('{}')
    invoke('--resume')
    active, inactive = (managed, pool) if record == 'batch.json' else (pool, managed)
    assert active.call_args.args[0].resume
    inactive.assert_not_called()


def test_incompatible_scheduler_option_fails_before_start(invoke_batch, capsys):
    invoke, _, pool, managed = invoke_batch
    with pytest.raises(SystemExit, match='2'):
        invoke('--scheduler', 'pool', '--memory-reserve-gib', '12')
    assert '--memory-reserve-gib' in capsys.readouterr().err
    pool.assert_not_called()
    managed.assert_not_called()


def test_default_batch_preserves_linux_containment(invoke_batch, monkeypatch):
    invoke, _, pool, managed = invoke_batch
    contain = Mock(return_value=0)
    monkeypatch.setattr(resources, 'contain_linux', contain)
    invoke('--mode', 'refine', '--repair-budget', 'unlimited')
    args = contain.call_args.args[0]
    assert args.resource_mode == 'dynamic'
    assert args.memory_target_percent == 90.
    pool.assert_not_called()
    managed.assert_not_called()
