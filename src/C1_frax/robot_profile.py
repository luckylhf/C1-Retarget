"""Target-specific geometry, source mapping, and executable speed limits."""

from math import isfinite
from typing import NamedTuple

ROBOT_ID = 'walker_c1_31'
ASSET_DIRECTORY = 'assets/C1'
MODEL_XML = 'mujoco/walker_c1_with_dummyhands.xml'
MODEL_URDF = 'urdf/walker_c1_with_dummyhands.urdf'
MODEL_MANIFEST = 'model.json'
VELOCITY_SOURCE = 'URDF joint limit velocity, cross-checked against model.json'
LINEAR_SPEED_BASIS = (
    'Single axis at rated speed; neutral MJCF Jacobian, plus a geometric upper bound '
    'using first perpendicular lever arm and downstream segment lengths.'
)

# The floating base has no actuator speed rating in this asset. Supply a value
# here only for a robot with an independently established base envelope.
ROOT_LINEAR_LIMIT_M_S = None
ROOT_ANGULAR_LIMIT_RAD_S = None

# Independent project tolerances, retaining the 1.0.3 effective settings.
# The velocity allowance is converted with max(fps, 30 Hz).
ROOT_NEIGHBOR_JUMP_FLOOR_M = .035
ROOT_EXTRA_DROP_TOLERANCE_M = .035
ROOT_SPEED_ALLOWANCE_STEP_M = .035

PELVIS_BODY = 'base_link'
TORSO_BODY = 'waist_roll_link'
HEAD_BODY = 'head_pitch_link'
TORSO_SUPPORT_BODIES = (TORSO_BODY,)
WAIST_JOINTS = ('waist_yaw_joint', 'waist_pitch_joint', 'waist_roll_joint')
HEAD_JOINTS = ('head_yaw_joint', 'head_pitch_joint')
WAIST_MEASUREMENT = 'shoulder_pitch_midpoint'
WAIST_MEASUREMENT_JOINTS = ('L_shoulder_pitch_joint', 'R_shoulder_pitch_joint')
SOLE_BAND_M = .006
SOLE_LENGTH_PERCENTILES = (5, 95)

LEG_AXES = ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee_pitch', 'ankle_pitch', 'ankle_roll')
ARM_AXES = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow_pitch',
            'elbow_yaw', 'wrist_pitch', 'wrist_roll')
SIDE_BODY_STEMS = dict(hip='hip_pitch', thigh='hip_yaw', knee='knee_pitch', foot='ankle_roll',
                       shoulder='shoulder_yaw', elbow='elbow_pitch', forearm='elbow_yaw',
                       wrist='wrist_pitch', hand='wrist_roll')
# Map solver roles to the original names; model files retain their vendor IDs.
VISUAL_GROUP = 2
COLLISION_GROUP = 3
DERIVED_COLLISION_GROUP = 4
COLLISION_SUFFIX = '_collision_0'
SIDE_LAYOUT = {}
for side, prefix in (('Left', 'L'), ('Right', 'R')):
    SIDE_LAYOUT[side] = dict(
        leg=tuple(f'{prefix}_{axis}_joint' for axis in LEG_AXES),
        arm=tuple(f'{prefix}_{axis}_joint' for axis in ARM_AXES),
        bodies={role: f'{prefix}_{stem}_link' for role, stem in SIDE_BODY_STEMS.items()}
        | {'tcp': f'{prefix}_dummy_hand_link'},
        sole_geom=f'{prefix}_ankle_roll_link_visual_0',
        ankle_mount_visual=f'{prefix}_ankle_pitch_link_visual_0',
        ankle_mount_collision=f'{prefix}_ankle_pitch_link_collision_0',
        shin_collision=f'{prefix}_knee_pitch_link_collision_0',
        pelvis_hip_collision_geoms=tuple(f'{prefix}_hip_{axis}_link_collision_0' for axis in ('roll', 'yaw')),
    )


class JointMotionLimit(NamedTuple):
    angular_rad_s: float
    linear_neutral_m_s: float
    linear_geometric_upper_m_s: float
    point: str


JOINT_ORDER = (*SIDE_LAYOUT['Left']['leg'], *SIDE_LAYOUT['Right']['leg'], *WAIST_JOINTS,
               *SIDE_LAYOUT['Left']['arm'], *SIDE_LAYOUT['Right']['arm'], *HEAD_JOINTS)
JOINT_COUNT = len(JOINT_ORDER)
POSE_SIZE = 3 + JOINT_COUNT


def joint_angular_limits(names, manifest=None):
    if manifest is None:
        import json
        from .paths import ASSETS
        manifest = json.loads((ASSETS / MODEL_MANIFEST).read_text())
    ratings = manifest['joint_limits']
    limits = []
    for name in names:
        limit = float(ratings[name]['velocity'])
        if not isfinite(limit) or limit <= 0:
            raise ValueError(f'Invalid angular speed limit for {name}: {limit}')
        limits.append(limit)
    return limits


# The canonical source landmarks consumed by contact preparation and IK.
SMPLX_BODY_JOINTS = dict(Hips='pelvis', Spine='spine1', Neck='neck', Head='head')
SMPLX_LIMB_JOINTS = dict(UpLeg='hip', Leg='knee', Foot='ankle', ToeBase='foot',
                         Arm='shoulder', ForeArm='elbow', Hand='wrist')
SMPLX_FINGER_JOINTS = dict(distal='middle1', thumb_side='index1', little_side='pinky1')
SMPLX_Y_UP_TO_Z_UP = ((1., 0., 0.), (0., 0., -1.), (0., 1., 0.))
SMPLX_PELVIS_LOCAL_UP = (0., 1., 0.)
SMPLX_ANKLE_LOCAL_UP = (0., 1., 0.)
SMPLX_ELBOW_CALIBRATION_RANGE_RAD = (.35, 2.5)
SMPLX_ELBOW_FALLBACK = {'Left': (0., 1., 0.), 'Right': (0., -1., 0.)}
SMPLX_SOLE_SUFFIXES = dict(all='_all', heel='_heel', toe='_toe', corners='_sole_corners')
SMPLX_FOOT_SKIN_WEIGHT = .5
SMPLX_SOLE_BAND_M = .012
SMPLX_SOLE_PERCENTILES = (25, 75)

# The torso and foot frames use the shipped MJCF's link-local XYZ axes.
# The dummy hands point along +Z, with mirrored index-to-pinky directions.
TCP_FORWARD = (0., 0., 1.)
TCP_WIDTH = {'Left': (0., -1., 0.), 'Right': (0., 1., 0.)}
FOREARM_WIDTH = (1., 0., 0.)
ELBOW_FLEXION_AXIS = (0., -1., 0.)
ELBOW_BEND_SIGN = -1.

COLLISION_TORSO_EXCLUDED_STEMS = ('shoulder', 'ankle', 'knee')

# NASA medical screening references inform the wrist preference and envelope
# before intersecting with the robot limits. These are ranges of motion in
# degrees, separate from the angular speed limits above.
NASA_HAND_REFERENCE = 'NASA OCHMO-STD-100.1A Rev A, page 82'
NASA_HAND_REFERENCE_URL = 'https://www.nasa.gov/wp-content/uploads/2023/04/ochmo-std-100.1a.pdf#page=82'
NASA_WRIST_ROM_DEG = (
    ('radial', 15, 20), ('ulnar', 30, 45),
    ('flexion', 70, 80), ('extension', 65, 85),
)
NASA_FOREARM_ROM_DEG = (('supination_neutral', 80, 90), ('pronation_neutral', 80, 90))
NASA_HAND_FUNCTIONS = (
    'composite_grip', 'full_finger_extension', 'intrinsic_and_thenar_muscle_condition',
    'thumb_to_finger_opposition',
)
WRIST_AXES = {
    'Left': (('radial', 'ulnar'), ('flexion', 'extension')),
    'Right': (('radial', 'ulnar'), ('extension', 'flexion')),
}
WRIST_RELATIVE_FRAME = 'C1 forearm-to-wrist Ry(J6) Rx(J7), followed by the fixed dummy-hand mount'


def wrist_profile(overrides=None):
    """Return independent wrist defaults for a conversion or replay."""
    return dict(
        reference=NASA_HAND_REFERENCE,
        url=NASA_HAND_REFERENCE_URL,
        soft_deg={axis: lower for axis, lower, _ in NASA_WRIST_ROM_DEG},
        maximum_deg={axis: upper for axis, _, upper in NASA_WRIST_ROM_DEG},
    ) | (overrides or {})
