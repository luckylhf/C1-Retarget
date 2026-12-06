import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from C1_frax import managed_batch, model_cache
from C1_frax.memory_queue import MemoryQueue
from C1_frax.resources import GIB, MIB


def test_exited_managed_slot_is_not_reused_as_a_warm_worker():
    slot = managed_batch.Slot({})
    slot.process = SimpleNamespace(pid=42, is_alive=lambda: False)

    assert slot.pid is None


def test_cold_worker_keeps_its_startup_forecast_until_initial_work_advances():
    startup_peak = int(2.75 * GIB) + 8_000 * 32 * 1024
    item = dict(mode='frax', startup_peak=startup_peak, observed_peak=512 * MIB)
    slot = SimpleNamespace(telemetry={'stage': 'initial'})
    queue = MemoryQueue(32)

    forecast = managed_batch.inflight_forecast(slot, item, queue, 'lafan', 8_000, 32 * 1024, GIB)
    assert forecast == startup_peak

    slot.telemetry = {'stage': 'local_repair'}
    forecast = managed_batch.inflight_forecast(slot, item, queue, 'lafan', 8_000, 32 * 1024, GIB)
    assert item['past_cold_start']
    assert forecast == GIB


def test_managed_ramp_delays_cold_launch_but_allows_warm_reuse(monkeypatch, tmp_path):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text('{}')
    inputs = {name: index for index, name in enumerate(('a', 'b', 'c'))}
    cases = [dict(id=name, input=name, source='lafan', input_sha256=name) for name in inputs]
    args = argparse.Namespace(manifest=manifest, output=tmp_path/'out', workers='auto', mode='auto',
                              profile='refine', pipeline='unified', budget=10., resource_mode='manual',
                              memory_reserve_gib=1., disk_reserve_gib=.001, worker_peak_gib=5.5,
                              worker_resident_gib=2.75, v8_worker_peak_gib=1., iterations=8,
                              initial_iterations=100, ramp=.25, resource_wait=0.)
    clock = 0.
    starts = []
    launch_peaks = []

    class Slot:
        pid = None
        jobs = 0
        memory_request = None
        telemetry = {}

        def __init__(self, options):
            pass

        def start(self, job, timeout):
            name = job['input']
            cold = self.pid is None
            if cold:
                self.pid = len(starts) + 1
            starts.append((name, clock, cold))
            self.done_at = clock + (.5 if name == 'a' else 2.5)

        def poll(self):
            if clock >= self.done_at:
                self.jobs += 1
                return dict(status='complete', quality='review')
            return None

        def close(self):
            self.pid = None

    def sleep(seconds):
        nonlocal clock
        clock += seconds

    def monitor():
        return dict(total=62 * GIB, available=50 * GIB, cgroup_limit=56 * GIB,
                    cgroup_headroom=50 * GIB)

    real_admit = managed_batch.res.can_admit

    def can_admit(snapshot, reserve, free, floor, running, candidate, used, shared):
        launch_peaks.append(candidate)
        return real_admit(snapshot, reserve, free, floor, running, candidate, used, shared)

    monkeypatch.setattr(managed_batch, 'load_manifest', lambda *args: cases)
    monkeypatch.setattr(managed_batch, 'duration_seconds', inputs.__getitem__)
    monkeypatch.setattr(managed_batch, 'static_identity', lambda: {'assets': {}})
    monkeypatch.setattr(managed_batch, 'time', SimpleNamespace(monotonic=lambda: clock, time=lambda: clock,
                                                              sleep=sleep))
    monkeypatch.setattr(managed_batch.MemoryLearning, 'predict', lambda *args, **kwargs: GIB)
    monkeypatch.setattr(managed_batch.res, 'workers', lambda value: 32)
    monkeypatch.setattr(managed_batch.res, 'output_frames', lambda path: 8_000)
    monkeypatch.setattr(managed_batch.res, 'state_root', lambda: tmp_path/'state')
    monkeypatch.setattr(managed_batch.res, 'process_memory', lambda pid: 512 * MIB if pid else 0)
    monkeypatch.setattr(managed_batch.res, 'release_memory', lambda: None)
    monkeypatch.setattr(managed_batch.res, 'can_admit', can_admit)
    monkeypatch.setattr(model_cache, 'prepare', lambda *args: None)

    managed_batch._run(args, Slot, monitor)

    assert starts == [('a', 0., True), ('b', pytest.approx(.5), False), ('c', pytest.approx(2.), True)]
    assert launch_peaks[-1] == int(2.75 * GIB) + 8_000 * 32 * 1024
    status = json.loads((Path(args.output)/'batch.json').read_text())
    assert status['status'] == 'complete'
    assert status['resources']['worker_pool']['counters']['process_starts'] == 2
