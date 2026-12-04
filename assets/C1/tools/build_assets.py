"""Import the Walker C1 V2 fixed-dummy-hand assets without rewriting them."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

MODEL = 'walker_c1_31'
STEM = 'walker_c1_with_dummyhands'
URDF = Path('urdf') / f'{STEM}.urdf'
MJCF = Path('mujoco') / f'{STEM}.xml'
PACKAGE_URI = 'package://walker_c1_description/'
FOOT_HULLS = {Path('meshes/foot_hulls') / f'{side}_ankle_roll_link.STL' for side in ('L', 'R')}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mesh_paths(urdf, mjcf):
    meshes = {Path(m.get('filename').removeprefix(PACKAGE_URI)) for m in urdf.iter('mesh')}
    # MuJoCo loads declared meshes even when no geom references them.
    meshes.update(Path(m.get('file')) for m in mjcf.findall('./asset/mesh'))
    return meshes


def import_model(source, target):
    urdf = ET.parse(source / URDF)
    mjcf = ET.parse(source / MJCF)
    joints = {j.get('name'): j.find('limit').attrib.copy() for j in urdf.findall('joint')
              if j.get('type') == 'revolute'}
    hinges = {j.get('name') for j in mjcf.findall('.//worldbody//joint') if j.get('type') == 'hinge'}
    motors = [m.get('joint') for m in mjcf.findall('./actuator/motor')]
    if len(joints) != 31 or joints.keys() != hinges or len(motors) != len(joints) or set(motors) != hinges:
        raise ValueError('Expected the same 31 named axes in the original URDF, MJCF and actuators')

    meshes = mesh_paths(urdf, mjcf) | FOOT_HULLS
    files = meshes | {URDF, MJCF, Path('LICENSE'), Path('NOTICE.md')}
    missing = sorted(str(rel) for rel in files if not (source / rel).is_file())
    if missing:
        raise FileNotFoundError(f'Incomplete C1 V2 asset source: {", ".join(missing)}')
    bodies = {body.get('name') for body in mjcf.iter('body')}
    rules = json.loads((source / 'config/collision_exclusions.json').read_text())
    exclusions = []
    for rule in rules['pairs']:
        names = [rule['body1'], rule['body2']]
        # Same-side ankle/shin filtering remains pose conditional in the scan.
        if set(names) <= bodies and not any('ankle_roll' in name for name in names):
            exclusions.append(dict(bodies=names, reason=rule['reason']))
    manifest = dict(robot=MODEL, head='actuated_yaw_pitch', hands='fixed_dummy_hands',
                    source=f'Walker_C1_Model_All/V2/{URDF.as_posix()}',
                    model_sha256=sha256(source / MJCF), urdf_sha256=sha256(source / URDF),
                    joint_names=list(joints), joint_limits=joints,
                    assembly_collision_exclusions=exclusions)
    for rel in sorted(files):
        output = target / rel
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / rel, output)
    (target / 'model.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{MODEL}: V2 models, {len(joints)} axes and {len(meshes)} mesh files including both foot hulls')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--target', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    import_model(args.source.resolve(), args.target.resolve())
