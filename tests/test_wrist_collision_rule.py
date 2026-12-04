"""C1 same-arm forearm/wrist-roll exclusion at the geometry entry points."""
import mujoco
import numpy as np
import pytest

from C1_frax.frax_arm_constraints import ArmGeometry
from C1_frax.refine_routing import collision_groups, submodel
from C1_frax.v8.robot import Robot
from C1_frax.v8.self_collision import CollisionModel, scan


@pytest.fixture(scope='module')
def model():
    return CollisionModel(Robot(), {'coverage': 'full'})


def pose(model):
    return np.r_[0., 0., 1., np.zeros(len(model.r.names))]


def pair_index(model, *names):
    pair = set(names)
    return next(i for i, row in enumerate(model.names) if set(row) == pair)


def test_wrist_exclusion_is_exact_and_uses_each_hardware_bound(model):
    rule = model.limit.wrist_rule
    expected = [pair_index(model, f'{side}_elbow_yaw_link_collision_0',
                          f'{side}_wrist_roll_link_collision_0') for side in ('L', 'R')]
    qpos = model.configuration.data.qpos.copy()
    np.testing.assert_array_equal(np.flatnonzero(rule.excluded(qpos)), sorted(expected))
    for side, other in zip(rule.sides, reversed(rule.sides)):
        np.testing.assert_array_equal(side['indices'], [expected[side['side'] == 'Right']])
        for axis, limit in enumerate(side['limits']):
            for endpoint, direction in zip(limit, (-1., 1.)):
                at_limit = qpos.copy()
                at_limit[side['qadr'][axis]] = np.float32(endpoint)
                assert rule.excluded(at_limit)[side['indices']].all()
                at_limit[side['qadr'][axis]] = endpoint + direction * 1e-5
                mask = rule.excluded(at_limit)
                assert not mask[side['indices']].any()
                assert mask[other['indices']].all()
            invalid = qpos.copy()
            invalid[side['qadr'][axis]] = np.nan
            assert not rule.excluded(invalid)[side['indices']].any()


def test_arm_solver_and_full_scan_keep_hand_hip_clearance_active(model):
    arm = ArmGeometry(None, model.r, 50.)
    wrist_pair = ('R_elbow_yaw_link_collision_0', 'R_wrist_roll_link_collision_0')
    hip_pair = ('R_hip_yaw_link_collision_0', 'R_dummy_hand_link_collision_0')
    wrist = pair_index(model, *wrist_pair)
    hip = pair_index(model, *hip_pair)
    arm_wrist = pair_index(arm.geometry, *wrist_pair)
    arm_hip = pair_index(arm.geometry, *hip_pair)
    local = submodel(model, collision_groups(model)['collision'])
    x = pose(model)
    j7 = model.r.sides['Right']['arm'][6]
    x[j7] = np.deg2rad(30.)
    for collision in (model, local):
        collision.update(x, np.eye(3))
        w = pair_index(collision, *wrist_pair)
        h = pair_index(collision, *hip_pair)
        a, b = collision.pairs[w]
        measured = mujoco.mj_geomDistance(collision.m, collision.configuration.data,
                                          int(a), int(b), collision.cfg['detection_m'], None)
        assert 0. < measured < collision.cfg['margin_m']
        assert collision.distances()[w] == collision.cfg['detection_m']
        assert collision.distances()[h] < -collision.cfg['penetration_tolerance_m']
        rows = collision.limit.compute_qp_inequalities(collision.configuration, 1.)
        assert np.isposinf(rows.h[w])
        np.testing.assert_array_equal(rows.G[w], 0.)
        assert np.isfinite(rows.h[h])

    G, gaps = arm.measure(x, np.eye(3))
    np.testing.assert_array_equal(G[arm_wrist], 0.)
    assert gaps[arm_wrist] > 0.
    assert gaps[arm_hip] < 0.
    report, events, _ = scan(model, np.array([x, x]), np.tile(np.eye(3), (2, 1, 1)), 8)
    assert all(wrist not in event['pairs'] for event in events)
    assert any(hip in event['pairs'] for event in events)
    assert report['conditional_exclusions']['arm_wrist']['policy'] == model.limit.wrist_rule.policy

    x[j7] = model.r.upper[j7] + .001
    G, gaps = arm.measure(x, np.eye(3))
    assert gaps[arm_wrist] < 0.
    assert np.linalg.norm(G[arm_wrist]) > 0.
