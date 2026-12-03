"""Head coordinates follow relative source motion and keep collision coverage."""

from dataclasses import replace
import json

import numpy as np
from scipy.spatial.transform import Rotation

from conftest import synthetic_mocap
from C1_frax.ik import FraxIK, targets as ik_targets
from C1_frax.robot_profile import HEAD_JOINTS, JOINT_COUNT
from C1_frax.v8 import convert
from C1_frax.v8.robot import Robot
from C1_frax.v8.solver import Objective
from C1_frax.v8.source import head_relative_target, limit_head_target


def test_head_yaw_pitch_follow_bvh_and_ignore_whole_body_yaw():
    body = synthetic_mocap()
    count = 48
    rotations = np.broadcast_to(np.eye(3), body.local_r[:count].shape).copy()
    motion = replace(body, local_p=body.local_p[:count], local_r=rotations)
    rest = convert.adapt(motion, 'mocap')
    mount = rest['r']['Head'][0].T @ rest['torso_r'][0]

    expected = np.zeros((count, 2))
    sweep = np.sin(np.linspace(0., np.pi, 16))
    expected[:16, 0] = .35 * sweep
    expected[16:32, 1] = -.25 * sweep
    rotations[:, motion.names.index('Head')] = (
        mount @ Rotation.from_euler('ZY', expected).as_matrix() @ mount.T
    )
    rotations[32:, motion.names.index('Hips')] = Rotation.from_euler(
        'Y', np.linspace(0., .25, 16)[:, None]).as_matrix()
    source = convert.adapt(motion, 'mocap')
    np.testing.assert_allclose(head_relative_target(source['torso_r'], source['head_r']),
                               Rotation.from_euler('ZY', expected).as_matrix(), atol=1e-12)

    robot = Robot()
    config = json.loads((convert.ROOT / 'config.json').read_text())
    convert.configure(robot, config['anatomy'])
    targets = convert.prepare(source, robot, config['contact'])
    rows, _ = FraxIK(3, 25, block_frames=32)(robot, targets, config['solver'])
    assert tuple(robot.names[-2:]) == HEAD_JOINTS
    assert rows.shape == (count, 3 + JOINT_COUNT)
    np.testing.assert_allclose(rows[:, -2:], expected, atol=np.deg2rad(2.))
    assert np.all(np.max(abs(np.diff(rows[:, -2:], axis=0)), axis=0) * targets['fps']
                  <= robot.speed_limits[-2:] + 1e-5)


def test_initial_and_window_solvers_use_asymmetric_head_limits():
    robot = Robot()
    requested = [[-120., 60.], [120., -65.], [12., -20.], [60., 15.]]
    ids = 3 + robot.head_joints
    expected = np.rad2deg(np.clip(np.deg2rad(requested), robot.lower[ids], robot.upper[ids]))
    relative = Rotation.from_euler('ZY', requested, degrees=True).as_matrix()
    bounded, saturated = limit_head_target(robot, relative)
    expected_matrices = Rotation.from_euler('ZY', expected, degrees=True).as_matrix()
    np.testing.assert_allclose(bounded, expected_matrices, atol=1e-12)
    np.testing.assert_array_equal(saturated, [[True, True], [True, True], [False, False], [False, False]])

    config = json.loads((convert.ROOT / 'config.json').read_text())
    prepared = convert.prepare(convert.adapt(synthetic_mocap(), 'mocap'), robot, config['contact'])
    prepared['head_r'][:4] = prepared['torso_r'][:4] @ relative
    np.testing.assert_allclose(ik_targets(prepared, robot)['head_relative_r'][:4], expected_matrices, atol=1e-12)
    for frame, matrix in enumerate(expected_matrices):
        objective = Objective(robot, prepared, frame, config['solver'])
        np.testing.assert_allclose(objective.head_target, matrix, atol=1e-12)


def test_candidate_export_clamps_only_finite_head_joints():
    robot = Robot()
    rows = np.tile(np.linspace(-.6, .6, 3 + JOINT_COUNT), (3, 1))
    head = 3 + robot.head_joints
    rows[:, head] = np.deg2rad([[-120., 70.], [120., -72.], [np.inf, np.nan]])
    stored = robot.export_rows(rows)
    rounded = rows.astype(np.float32)
    np.testing.assert_array_equal(stored[:, :head[0]], rounded[:, :head[0]])
    np.testing.assert_array_equal(stored[2, head], rounded[2, head])
    np.testing.assert_allclose(stored[:2, head],
                               [[robot.lower[head[0]], robot.upper[head[1]]],
                                [robot.upper[head[0]], robot.lower[head[1]]]], atol=1e-7)
    assert (stored[:2, head] >= robot.lower[head]).all()
    assert (stored[:2, head] <= robot.upper[head]).all()
