"""C1 collision exclusions for declared assemblies inside their joint limits."""
import numpy as np
from .robot_profile import SIDE_LAYOUT
import mink
from mink.limits.limit import Constraint

# Only absorb float32 representation of an XML endpoint (under 0.000006 deg).
LIMIT_NUMERICAL_TOLERANCE_RAD = 1e-7


class _SameSideJointLimitRule:
    def __init__(self, model, pairs):
        pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
        bodies = model.geom_bodyid[pairs]
        self.size = len(pairs)
        self.sides = []
        for side, layout in SIDE_LAYOUT.items():
            first, second = (model.body(layout['bodies'][role]).id for role in self.body_roles)
            indices = np.flatnonzero(((bodies[:, 0] == first) & (bodies[:, 1] == second)) |
                                     ((bodies[:, 0] == second) & (bodies[:, 1] == first)))
            joints = [model.joint(name).id for name in layout[self.limb][-2:]]
            if not np.all(model.jnt_limited[joints]):
                raise ValueError(f'{self.policy} requires bounded joints')
            limits = model.jnt_range[joints].copy()
            if not np.isfinite(limits).all():
                raise ValueError(f'{self.policy} requires finite joint limits')
            self.sides.append(dict(side=side, indices=indices,
                                   qadr=model.jnt_qposadr[joints].copy(), limits=limits,
                                   joints=[model.joint(j).name for j in joints],
                                   pairs=[[model.geom(a).name, model.geom(b).name]
                                          for a, b in pairs[indices]]))

    def excluded(self, qpos):
        mask = np.zeros(self.size, dtype=bool)
        for side in self.sides:
            if not len(side['indices']):
                continue
            angles = np.asarray(qpos)[side['qadr']]
            limits = side['limits']
            if (np.isfinite(angles).all() and
                    np.all(angles >= limits[:, 0] - LIMIT_NUMERICAL_TOLERANCE_RAD) and
                    np.all(angles <= limits[:, 1] + LIMIT_NUMERICAL_TOLERANCE_RAD)):
                mask[side['indices']] = True
        return mask

    def describe(self):
        return dict(policy=self.policy, basis='user_declared_collision_exclusion_not_measured_clearance',
                    condition=self.condition,
                    numerical_tolerance_rad=LIMIT_NUMERICAL_TOLERANCE_RAD,
                    applies_to=self.applies_to,
                    sides=[dict(side=s['side'], joints=s['joints'], limits_rad=s['limits'].tolist(),
                                conditional_pair_count=len(s['indices']), pairs=s['pairs'])
                           for s in self.sides])


class SameLegAnkleRule(_SameSideJointLimitRule):
    policy = 'same_leg_foot_shin_within_ankle_limits_v1'
    limb = 'leg'
    body_roles = ('knee', 'foot')
    condition = 'both same-side ankle pitch and roll within inclusive XML joint limits'
    applies_to = 'same-side knee_pitch shin body versus ankle_roll foot body only'


class SameArmWristRule(_SameSideJointLimitRule):
    # Both bodies move together under J5. Their relative pose depends on J6/J7.
    policy = 'same_arm_j5_j7_within_wrist_limits_v1'
    limb = 'arm'
    body_roles = ('forearm', 'hand')
    condition = 'both same-side J6 wrist pitch and J7 wrist roll within inclusive XML joint limits'
    applies_to = 'same-side J5 elbow_yaw forearm body versus J7 wrist_roll body only'


class ConditionalCollisionAvoidanceLimit(mink.CollisionAvoidanceLimit):
    """The same per-pose exclusion for every consumer of Mink collision rows."""
    def __init__(self, model, geom_pairs, **kwargs):
        super().__init__(model, geom_pairs, **kwargs)
        self.ankle_rule = SameLegAnkleRule(model, self.geom_id_pairs)
        self.wrist_rule = SameArmWristRule(model, self.geom_id_pairs)

    def excluded_pairs(self, configuration):
        qpos = configuration.data.qpos
        return self.ankle_rule.excluded(qpos) | self.wrist_rule.excluded(qpos)

    def describe_exclusions(self):
        return dict(self.ankle_rule.describe(), arm_wrist=self.wrist_rule.describe())

    def compute_qp_inequalities(self, configuration, dt):
        result = super().compute_qp_inequalities(configuration, dt)
        excluded = self.excluded_pairs(configuration)
        if excluded.any():
            result.G[excluded] = 0.
            result.h[excluded] = np.inf
        return Constraint(G=result.G, h=result.h)
