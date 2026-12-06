"""Conversion entry points must apply production defaults and preserve resumes."""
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
        ((), 'refine', 'unlimited', 1),
        (('--mode', 'fast'), 'fast', None, 1),
        (('--repair-budget', '12.5', '--audit-workers', '2'), 'refine', 12.5, 2),
    ],
)
def test_batch_defaults_to_pool_in_both_profiles(invoke_batch, options, mode, budget, audit_workers):
    invoke, _, pool, managed = invoke_batch
    invoke(*options)
    managed.assert_not_called()
    args = pool.call_args.args[0]
    assert (args.mode, args.repair_budget, args.audit_workers) == (mode, budget, audit_workers)
    assert args.ramp == 2.0
    assert args.budget is args.deadline is None


@pytest.mark.parametrize(('options', 'mode', 'repair_budget'), [
    ((), 'refine', 'unlimited'),
    (('--mode', 'fast'), 'fast', None),
    (('--repair-budget', '12.5'), 'refine', 12.5),
])
def test_convert_applies_production_defaults(monkeypatch, tmp_path, options, mode, repair_budget):
    run = Mock(return_value={'status': 'accepted'})
    monkeypatch.setattr(cli, 'single_auto', run)
    monkeypatch.setattr(sys, 'argv', ['C1_frax', 'convert', str(tmp_path / 'motion.bvh'),
                                    str(tmp_path / 'outputs'), *options])
    cli.main()
    args = run.call_args.args[0]
    assert (args.profile, args.refine_flow, args.repair_budget) == (mode, 'A', repair_budget)
    assert args.budget is args.deadline is None


@pytest.mark.parametrize(
    'options',
    [
        ('--scheduler', 'managed'),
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


@pytest.mark.parametrize(('scheduler', 'mode', 'repair_budget'), [
    ('pool', 'fast', None),
    ('pool', 'refine', None),
    ('pool', 'refine', 12.5),
    ('pool', 'refine', 'unlimited'),
    ('managed', 'fast', None),
    ('managed', 'refine', 12.5),
])
def test_resume_preserves_recorded_scheduler_and_conversion_defaults(invoke_batch, scheduler, mode, repair_budget):
    invoke, output, pool, managed = invoke_batch
    output.mkdir()
    if scheduler == 'pool':
        spec = {'schema': 1, 'options': {'repair_budget': repair_budget}}
        if mode == 'fast':
            spec['mode'] = mode
        (output / 'pool_batch.json').write_text(json.dumps(spec))
    else:
        (output / 'batch.json').write_text('{}')
        contract = {'profile': mode, 'repair_budget': repair_budget}
        (output / 'conversion_contract.json').write_text(json.dumps(contract))
    invoke('--resume')
    active, inactive = (pool, managed) if scheduler == 'pool' else (managed, pool)
    inactive.assert_not_called()
    args = active.call_args.args[0]
    assert args.resume
    assert (args.mode if scheduler == 'pool' else args.profile) == mode
    assert args.repair_budget == repair_budget


@pytest.mark.parametrize(('options', 'conflict'), [
    (('--mode=refine',), '--mode'),
    (('--repair-budget', '12.5'), '--repair-budget'),
    (('--bvh-trans', 'absolute'), '--bvh-translations'),
])
def test_pool_resume_rejects_explicit_conversion_conflicts(invoke_batch, capsys, options, conflict):
    invoke, output, pool, managed = invoke_batch
    output.mkdir()
    spec = {'schema': 1, 'mode': 'fast', 'options': {'repair_budget': None, 'bvh_translations': 'offset'}}
    (output / 'pool_batch.json').write_text(json.dumps(spec))

    with pytest.raises(SystemExit, match='2'):
        invoke('--resume', *options)
    assert f'Resume option {conflict} differs from recorded value' in capsys.readouterr().err
    pool.assert_not_called()
    managed.assert_not_called()


def test_pool_resume_restores_recorded_conversion_options_with_a_fresh_budget(invoke_batch, tmp_path, monkeypatch):
    invoke, output, pool, _ = invoke_batch
    output.mkdir()
    options = dict(bvh_units='mm', bvh_translations='offset', foot_contact='v1', iterations=11,
                   initial_iterations=75, allow_local_slowdown=False, repair_budget=12.5,
                   grounding='contact', input_fps=24, up_axis='z', units='m',
                   smplx_python=str(tmp_path/'original-python'),
                   body_models=str((tmp_path/'original-models').resolve()))
    (output/'pool_batch.json').write_text(json.dumps({'schema': 1, 'options': options}))
    monkeypatch.setenv('SMPLX_PYTHON', str(tmp_path/'different-python'))
    monkeypatch.setenv('SMPLX_MODEL_DIR', str(tmp_path/'different-models'))

    invoke('--resume', '--bvh-units', 'mm', '--budget', '2m', '--workers', '2', '--audit-workers', '2')

    args = pool.call_args.args[0]
    restored = {name: getattr(args, name) for name in options}
    restored['body_models'] = str(restored['body_models'])
    assert restored == options
    assert (args.mode, args.budget, args.workers, args.audit_workers) == ('refine', 120, '2', 2)


def test_managed_resume_restores_recorded_conversion_and_segmentation(invoke_batch, capsys):
    invoke, output, pool, managed = invoke_batch
    output.mkdir()
    (output/'batch.json').write_text(json.dumps({'stage_order': ['frax_initial', 'frax_repair']}))
    contract = dict(profile='refine', refine_flow='C', ik_block_frames=64, repair_budget=None,
                    bvh_units='m', bvh_translations='offset', foot_contact='v1', iterations=9,
                    initial_iterations=65, allow_local_slowdown=False)
    (output/'conversion_contract.json').write_text(json.dumps(contract))

    with pytest.raises(SystemExit, match='2'):
        invoke('--resume', '--allow-local-slowdown')
    assert 'Resume option --allow-local-slowdown differs from recorded value' in capsys.readouterr().err
    pool.assert_not_called()
    managed.assert_not_called()

    invoke('--resume', '--budget', '3m', '--workers', '4')
    args = managed.call_args.args[0]
    assert {name: getattr(args, name) for name in contract} == contract
    assert (args.segmented, args.budget, args.workers) == (True, 180, '4')


def test_resume_requires_a_recorded_batch_before_dispatch(invoke_batch, capsys):
    invoke, _, pool, managed = invoke_batch
    with pytest.raises(SystemExit, match='2'):
        invoke('--resume')
    assert '--resume requires an existing pool_batch.json or batch.json' in capsys.readouterr().err
    pool.assert_not_called()
    managed.assert_not_called()


def test_pool_fast_rejects_explicit_repair_budget(invoke_batch, capsys):
    invoke, _, pool, managed = invoke_batch
    with pytest.raises(SystemExit, match='2'):
        invoke('--mode', 'fast', '--repair-budget', '12.5')
    assert '--repair-budget' in capsys.readouterr().err
    pool.assert_not_called()
    managed.assert_not_called()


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
    invoke()
    args = contain.call_args.args[0]
    assert args.resource_mode == 'dynamic'
    assert args.memory_target_percent == 90.
    pool.assert_not_called()
    managed.assert_not_called()


@pytest.mark.parametrize(('duration', 'seconds'), [('10', 10), ('0.5s', .5), ('30m', 1800), ('1.5h', 5400)])
def test_total_budget_preserves_pool(invoke_batch, duration, seconds):
    invoke, _, pool, managed = invoke_batch
    invoke('--budget', duration)

    args = pool.call_args.args[0]
    assert args.budget == seconds
    assert args.deadline - args.run_started == pytest.approx(seconds)
    managed.assert_not_called()


def test_pool_resume_takes_fresh_total_budget(invoke_batch):
    invoke, output, pool, managed = invoke_batch
    output.mkdir()
    spec = {'schema': 1, 'mode': 'fast', 'options': {'repair_budget': None}}
    (output / 'pool_batch.json').write_text(json.dumps(spec))

    invoke('--resume', '--scheduler', 'pool', '--budget', '2m')

    args = pool.call_args.args[0]
    assert (args.mode, args.repair_budget, args.budget) == ('fast', None, 120)
    managed.assert_not_called()


@pytest.mark.parametrize('duration', ['0', '-2m', 'infs', 'nan', '2d'])
def test_invalid_total_budget_fails_before_dispatch(invoke_batch, duration, capsys):
    invoke, _, pool, managed = invoke_batch
    with pytest.raises(SystemExit, match='2'):
        invoke('--budget=' + duration)
    assert 'positive finite duration' in capsys.readouterr().err
    pool.assert_not_called()
    managed.assert_not_called()


@pytest.mark.parametrize('command', ['convert', 'batch'])
def test_daily_help_and_advanced_help_are_separate(monkeypatch, capsys, command):
    for flag in ('--help', '--help-all'):
        monkeypatch.setattr(sys, 'argv', ['C1_frax', command, flag])
        with pytest.raises(SystemExit) as result:
            cli.main()
        assert result.value.code == 0
        help_text = capsys.readouterr().out
        assert '--mode' in help_text and '--budget' in help_text
        assert ('--repair-budget' in help_text) == (flag == '--help-all')
        if command == 'batch':
            assert '--resume' in help_text
            assert ('--capacity-scheduler' in help_text) == (flag == '--help-all')


def test_scoped_batch_uses_original_clock(invoke_batch, monkeypatch):
    invoke, _, pool, _ = invoke_batch
    original = resources.time.monotonic() - 5
    monkeypatch.setenv('C1_FRAX_RESOURCE_SCOPE', 'C1_frax-test.scope')
    monkeypatch.setenv('C1_FRAX_RUN_STARTED', str(original))
    invoke('--budget', '10')

    args = pool.call_args.args[0]
    assert args.run_started == original
    assert args.deadline == original + 10
