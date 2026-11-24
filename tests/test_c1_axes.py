import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from C1_frax.adaptive_refine import window_targets
from C1_frax.ik import FraxIK
from C1_frax.robot_profile import HEAD_JOINTS
from C1_frax.v8.robot import Robot


def test_all_c1_motors_are_active_and_both_head_axes_follow_source(c1_synthetic_clip):
    config, targets, _ = c1_synthetic_clip
    robot = Robot()
    assert len(robot.names) == robot.m.nu == 31
    np.testing.assert_array_equal(np.sort(robot.jids), np.sort(robot.m.actuator_trnid[:, 0]))
    for jid, col in zip(robot.jids, robot.dadr):
        body = int(robot.m.jnt_bodyid[jid])
        jac = np.zeros((3, robot.m.nv))
        mujoco.mj_jacBody(robot.m, robot.d, None, jac, body)
        np.testing.assert_allclose(np.linalg.norm(jac[:, col]), 1.)

    t = window_targets(targets, 0, 12, len(targets['root_r']))
    angles = np.column_stack([np.linspace(0., .4, 12), np.linspace(0., .25, 12)])
    t['head_r'] = t['torso_r'] @ Rotation.from_euler('ZY', angles).as_matrix()
    from C1_frax.v8.anatomy import configure
    configure(robot, config['anatomy'])
    rows, _ = FraxIK(3, 25, block_frames=32)(robot, t, config['solver'])
    indices = [robot.names.index(name) for name in HEAD_JOINTS]
    head = rows[:, np.array(indices) + 3]
    np.testing.assert_allclose(head[-1], angles[-1], atol=.025)
    assert np.all(np.ptp(head, axis=0) > .20)
    assert np.all(np.abs(np.diff(head, axis=0)) * t['fps'] <= robot.speed_limits[indices] + 1e-8)
