import argparse
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from collections import defaultdict, deque
from scipy.spatial.transform import Rotation as R

def parse_xyz_rpy(elem):
    xyz = np.zeros(3)
    rpy = np.zeros(3)
    if elem is not None:
        if 'xyz' in elem.attrib:
            xyz = np.fromstring(elem.attrib['xyz'], sep=' ')
        if 'rpy' in elem.attrib:
            rpy = np.fromstring(elem.attrib['rpy'], sep=' ')
    return xyz, rpy

def T_from_xyz_rpy(xyz, rpy):
    T = np.eye(4)
    # URDF uses fixed-axis roll-pitch-yaw (X-Y-Z) in radians.
    # Use intrinsic 'xyz' order matching URDF's rpy convention.
    T[:3, :3] = R.from_euler('xyz', [rpy[0], rpy[1], rpy[2]], degrees=False).as_matrix()
    T[:3, 3] = xyz
    return T

def parse_urdf(path):
    root = ET.parse(path).getroot()
    link_names = set()
    visuals_by_link = defaultdict(list)
    for l in root.findall('link'):
        name = l.attrib['name']
        link_names.add(name)
        for v in l.findall('visual'):
            v_xyz, v_rpy = parse_xyz_rpy(v.find('origin'))
            geom = v.find('geometry')
            if geom is None:
                continue
            if geom.find('box') is not None:
                size = np.fromstring(geom.find('box').attrib['size'], sep=' ')
                visuals_by_link[name].append({'type': 'box', 'size': size, 'xyz': v_xyz, 'rpy': v_rpy})
            elif geom.find('sphere') is not None:
                radius = float(geom.find('sphere').attrib['radius'])
                visuals_by_link[name].append({'type': 'sphere', 'radius': radius, 'xyz': v_xyz, 'rpy': v_rpy})
            elif geom.find('cylinder') is not None:
                radius = float(geom.find('cylinder').attrib['radius'])
                length = float(geom.find('cylinder').attrib['length'])
                visuals_by_link[name].append({'type': 'cylinder', 'radius': radius, 'length': length, 'xyz': v_xyz, 'rpy': v_rpy})

    joints = []
    children_of = defaultdict(list)
    parents = {}
    for j in root.findall('joint'):
        parent = j.find('parent').attrib['link']
        child  = j.find('child').attrib['link']
        joint_type = j.attrib.get('type', 'revolute')
        joint_name = j.attrib.get('name', '')
        xyz, rpy = parse_xyz_rpy(j.find('origin'))
        axis = np.array([0,0,1])
        axis_elem = j.find('axis')
        if axis_elem is not None and 'xyz' in axis_elem.attrib:
            axis = np.fromstring(axis_elem.attrib['xyz'], sep=' ')
            norm = np.linalg.norm(axis)
            if norm > 0:
                axis = axis / norm
        joints.append({'name': joint_name, 'parent': parent, 'child': child, 'type': joint_type, 'xyz': xyz, 'rpy': rpy, 'axis': axis})
        children_of[parent].append(child)
        parents[child] = parent

    base = next(iter(link_names - parents.keys()))
    return link_names, joints, children_of, base, visuals_by_link

def compute_transforms(joints, base, joint_angles):
    """Compute world transforms for each link given revolute joint angles.

    joint_angles is an array of angles for REVOLUTE joints only, ordered by
    the appearance of revolute joints in the URDF. Fixed joints are included
    in the kinematic chain with zero rotation.
    """
    T_world = {base: np.eye(4)}
    out_edges = defaultdict(list)

    # Map joint index -> revolute angle index
    rev_index_map = {}
    angle_cursor = 0
    for j_idx, j in enumerate(joints):
        if j.get('type') == 'revolute':
            rev_index_map[j_idx] = angle_cursor
            angle_cursor += 1
        out_edges[j['parent']].append(j_idx)

    assert len(joint_angles) == angle_cursor, f"Expected {angle_cursor} revolute joint angles, got {len(joint_angles)}"

    q = deque([base])
    while q:
        parent_link = q.popleft()
        for j_idx in out_edges[parent_link]:
            j = joints[j_idx]
            # Parent->joint origin transform
            T_pj = T_from_xyz_rpy(j['xyz'], j['rpy'])
            # Rotation about the joint axis (in the joint frame)
            theta = 0.0
            if j.get('type') == 'revolute':
                theta = float(joint_angles[rev_index_map[j_idx]])
            axis = j['axis']
            R_axis = R.from_rotvec(axis * theta).as_matrix() if np.linalg.norm(axis) > 0 else np.eye(3)
            T_rot = np.eye(4)
            T_rot[:3, :3] = R_axis

            T_parent_child = T_pj @ T_rot
            child = j['child']
            T_world[child] = T_world[parent_link] @ T_parent_child
            q.append(child)
    return T_world

def make_link_box(p0, p1, thickness):
    v = p1 - p0
    length = np.linalg.norm(v)
    if length < 1e-9: return None
    dir_z = v / length
    Rmat = trimesh.geometry.align_vectors([0,0,1], dir_z)
    center = (p0 + p1) / 2
    box = trimesh.creation.box([thickness, thickness, length])
    T = np.eye(4)
    T[:3, :3] = Rmat[:3, :3]
    T[:3, 3] = center
    box.apply_transform(T)
    return box

def render_link_visuals(visuals_by_link, T_world, add_joint=True, joints=[], joint_endpoints=None):
    """Render link geometry.
    - When add_joint is False, render URDF link visuals exactly (viewer match).
    - When add_joint is True, ignore link visuals and draw bars that connect
      from the parent joint cylinder tip to the child joint ring plane.
    """
    assert (add_joint and len(joints) > 0) or (not add_joint and len(joints) == 0)
    if add_joint:
        assert joint_endpoints is not None, "joint_endpoints required when add_joint=True"

    meshes = []

    if not add_joint:
        for link_name, visuals in visuals_by_link.items():
            if link_name not in T_world:
                continue
            T_wl = T_world[link_name]
            for vis in visuals:
                T_lv = T_from_xyz_rpy(vis['xyz'], vis['rpy'])
                T_wv = T_wl @ T_lv
                if vis['type'] == 'box':
                    geom = trimesh.creation.box(vis['size'])
                elif vis['type'] == 'cylinder':
                    geom = trimesh.creation.cylinder(radius=vis['radius'], height=vis['length'])
                else:
                    continue
                geom.apply_transform(T_wv)
                meshes.append(geom)
        return meshes

    # add_joint: generate bars between joint endpoints (from joints already placed)
    params = joint_params()

    # Use endpoints provided by joint rendering step
    revolute = [j for j in joints if j.get('type') == 'revolute']

    # Build maps:
    # - link -> producing revolute joint name (if any)
    prod_by_link_rev = {j['child']: j['name'] for j in revolute}
    # - link -> producing joint (any type)
    prod_by_link_any = {j['child']: j for j in joints}
    # - link -> list of child revolute joint names
    children_by_link = {}
    for j in revolute:
        children_by_link.setdefault(j['parent'], []).append(j['name'])

    # Deterministic iteration: sets/dicts would make mesh/name ordering vary across runs.
    for link, child_joint_names in children_by_link.items():
        child_joint_names.sort()

    # Create bars for links that have child joints; for leaf links render URDF visuals as-is
    drawn = set()
    all_links = sorted(T_world.keys())
    link_names = []
    for link_name in all_links:
        if children_by_link.get(link_name):
            # Rotated/connected bar(s) with gap offsets at both ends
            # Determine start: prefer parent revolute's cylinder tip; if produced by fixed, use fixed joint origin
            start = None
            if link_name in prod_by_link_rev:
                prod_joint_name = prod_by_link_rev[link_name]
                start = joint_endpoints[prod_joint_name]['parent_tip']
            else:
                # Produced by a fixed joint (e.g., pre-link): use the fixed joint origin in world
                j_prod = prod_by_link_any.get(link_name, None)
                if j_prod is not None and j_prod.get('type') == 'fixed':
                    T_w_parent = T_world.get(j_prod['parent'])
                    if T_w_parent is not None:
                        T_pj = T_from_xyz_rpy(j_prod['xyz'], j_prod['rpy'])
                        T_wj = T_w_parent @ T_pj
                        start = T_wj[:3, 3].copy()
            if start is None:
                # Fallback to link frame origin if no producing joint info found
                if link_name in T_world:
                    start = T_world[link_name][:3, 3].copy()
                else:
                    continue
            for child_joint_name in children_by_link.get(link_name, []):
                end = joint_endpoints[child_joint_name]['child_tip']
                key = (tuple(np.round(start, 6)), tuple(np.round(end, 6)))
                if key in drawn:
                    continue
                # Apply start/end gaps similar to leaf links
                dir_vec = end - start
                span = np.linalg.norm(dir_vec)
                if span > 1e-9:
                    dir_unit = dir_vec / span
                    start_adj = start + dir_unit * params['link_parent_gap']
                    end_adj = end - dir_unit * params['link_child_gap']
                    bar = make_link_box(start_adj, end_adj, params['thickness'])
                    if bar:
                        meshes.append(bar)
                        link_names.append(link_name)
                drawn.add(key)
        else:
            # Leaf or non-revolute-produced link: ensure parent start is correct.
            # If it's a leaf (produced by a revolute but has no revolute children),
            # draw a bar from the parent joint's parent_tip with the correct transform and dimension from URDF
            if link_name not in T_world or link_name not in visuals_by_link:
                continue
            T_wl = T_world[link_name]

            # Compute endpoint for leaf link bar: prefer tip fixed-joint world position; fallback to centroid
            centroids = []
            for vis in visuals_by_link[link_name]:
                T_lv = T_from_xyz_rpy(vis['xyz'], vis['rpy'])
                T_wv = T_wl @ T_lv
                centroids.append(T_wv[:3, 3])
            tip_world = None
            # Search for a fixed joint whose parent is this link (tip joint)
            for j in joints:
                if j.get('type') == 'fixed' and j['parent'] == link_name:
                    T_pj = T_from_xyz_rpy(j['xyz'], j['rpy'])
                    T_wj = T_wl @ T_pj
                    tip_world = T_wj[:3, 3].copy()
                    break
            if centroids or tip_world is not None:
                end_point = tip_world if tip_world is not None else np.mean(np.stack(centroids, axis=0), axis=0)
                # Determine start point: prefer revolute parent_tip; fall back to fixed joint origin if produced by fixed
                start = None
                if link_name in prod_by_link_rev:
                    pj_name = prod_by_link_rev[link_name]
                    start = joint_endpoints[pj_name]['parent_tip']
                else:
                    j_prod = prod_by_link_any.get(link_name, None)
                    if j_prod is not None and j_prod.get('type') == 'fixed':
                        T_w_parent = T_world.get(j_prod['parent'])
                        if T_w_parent is not None:
                            T_pj = T_from_xyz_rpy(j_prod['xyz'], j_prod['rpy'])
                            T_wj = T_w_parent @ T_pj
                            start = T_wj[:3, 3].copy()
                if start is None:
                    # As a last resort, use the link origin
                    start = T_wl[:3, 3].copy()
                end = end_point
                # Shorten bar to avoid penetrating joint shapes
                dir_vec = end - start
                leaf_length = np.linalg.norm(dir_vec)
                if leaf_length > 1e-9:
                    dir_unit = dir_vec / leaf_length
                    start_adj = start + dir_unit * params['link_parent_gap']
                    end_adj = end - dir_unit * params['link_child_gap']
                    bar = make_link_box(start_adj, end_adj, params['thickness'])
                    if bar:
                        meshes.append(bar)
                        link_names.append(link_name)
    return meshes, link_names

def render_revolute_joint_meshes(joints, T_world, params, flip_index=None, flip_axis=None, skip_ids=[], 
                                verbose=False, joint_pos_only=False):
    meshes = []
    endpoints = {}
    if flip_index is None: flip_index = np.zeros(len(joints), dtype=bool)
    if flip_axis is None: flip_axis = np.zeros(len(joints), dtype=bool)
    revolute_id = 0 
    for idx, j in enumerate(joints):
        if j.get('type') != 'revolute':
            continue

        # World transform of joint frame
        T_w_parent = T_world[j['parent']]
        T_pj = T_from_xyz_rpy(j['xyz'], j['rpy'])
        T_wj = T_w_parent @ T_pj

        # Axis in world
        axis_w = (T_wj[:3, :3] @ j['axis']).reshape(3)
        Rax = trimesh.geometry.align_vectors([0, 0, 1], axis_w)

        # Base ring plane centered at joint origin shifted by -shaft_len/2 along axis
        if flip_axis[revolute_id]: axis_w = -axis_w
        base_pos = T_wj[:3, 3] - axis_w * (params['shaft_len'] * 0.5)
        # base_pos = T_wj[:3, 3]

        if joint_pos_only:
            plate = trimesh.creation.cylinder(params['shaft_radius'] + params['clearance'], params['clearance']*2.0)
            T_plate = np.eye(4)
            T_plate[:3, :3] = Rax[:3, :3]
            T_plate[:3, 3] = T_wj[:3, 3]
            plate.apply_transform(T_plate)
            if idx not in skip_ids: meshes.append(plate)

        # Ring attached to parent at the (offset) joint plane
        T_ring = np.eye(4)
        T_ring[:3, :3] = Rax[:3, :3]
        T_ring[:3, 3] = base_pos
        ring = trimesh.creation.annulus(
            params['shaft_radius'] + params['clearance'],
            params['shaft_radius'] + params['clearance'] + params['wall'],
            params['ring_len']
        )
        ring.apply_transform(T_ring)
        # Color flipped joints red
        try:
            if flip_index[revolute_id]:
                ring.visual.face_colors = [255, 0, 0, 255]
        except Exception:
            pass
        if idx not in skip_ids and not joint_pos_only: meshes.append(ring)

        # Cylinder: center at ring plane + 0.25*L along axis (no extra offset; ring already moved)
        T_shaft = T_ring.copy()
        base_center = base_pos + axis_w * (params['shaft_len'] * 0.25)
        T_shaft[:3, 3] = base_center
        shaft_len = params['shaft_len'] + params['clearance']*3.0
        shaft = trimesh.creation.cylinder(params['shaft_radius'], shaft_len)
        shaft.apply_transform(T_shaft)
        if idx not in skip_ids and not joint_pos_only: meshes.append(shaft)

        # add a small disk to the end of the shaft on the other side of the ring
        disk = trimesh.creation.cylinder(params['shaft_radius'] + params['wall'], params['clearance']*4.0)
        T_disk = T_shaft.copy()
        T_disk[:3, 3] = base_center - axis_w * (params['shaft_len'] * 0.5 + params['clearance']*3.2)
        disk.apply_transform(T_disk)
        if idx not in skip_ids and not joint_pos_only: meshes.append(disk)

        # Add a smaller cap just beyond the ring on the opposite side (outside the ring) with a tolerance gap
        small_h = params['clearance'] * 2.0
        small_r = params['shaft_radius'] + params['clearance']*2.0
        tol = params['clearance'] * 1.0
        small_cap = trimesh.creation.cylinder(small_r, small_h)
        T_small = T_ring.copy()
        # Place center slightly outside the ring: base_pos - axis*(ring_len/2 + tol + small_h/2)
        T_small[:3, 3] = base_pos + axis_w * (params['ring_len'] * 0.5 + tol + 0.5 * small_h)
        small_cap.apply_transform(T_small)
        if idx not in skip_ids and not joint_pos_only: meshes.append(small_cap)

        child_tip = base_pos - axis_w * (params['shaft_len'] * 0.1)
        parent_tip = base_pos + axis_w * (params['shaft_len'] * 0.60)
        if flip_index[revolute_id]:
            child_tip = base_pos + axis_w * (params['shaft_len'] * 0.75)
            parent_tip = base_pos - axis_w * (params['shaft_len'] * 0.1)
            if verbose:
                print(f"Flipping joint {j['name']}")
                print(f"    Parent tip: {parent_tip}, Child tip: {child_tip}")
                print(f"    Axis: {axis_w}")
                print(f"    Flipped Child tip: {child_tip}, Parent tip: {parent_tip}")
        revolute_id += 1

        # Save endpoints for link construction
        endpoints[j['name']] = {
            'child_tip': child_tip,
            'parent_tip': parent_tip,
        }

    return meshes, endpoints

def joint_params():
    return {
        "thickness": 0.004,      # Link thickness
        "shaft_radius": 0.003,   # Center cylinder radius (child attachment)
        "clearance": 0.00025,     # Clearance between shaft and ring
        "wall": 0.002,           # Ring wall thickness
        "ring_len": 0.005,       # Length of outer ring
        "shaft_len": 0.010,      # Length of center cylinder (twice the ring length)
        # Gaps to avoid links penetrating joint meshes when connecting endpoints
        "link_parent_gap": 0.001, # Pull back from parent cylinder tip along the link (m)
        "link_child_gap": 0.000 # Pull back from child ring plane along the link (m)
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", default="../script/kinematic_tree.urdf")
    ap.add_argument("--out", default="tree.stl")
    args = ap.parse_args()

    add_joint = True

    links, joints, children_of, base, visuals_by_link = parse_urdf(args.urdf)
    # Provide angles for revolute joints only; fixed joints are ignored in FK
    revolute_count = sum(1 for j in joints if j.get('type') == 'revolute')
    joint_angles = np.zeros(revolute_count)
    T_world = compute_transforms(joints, base, joint_angles)

    params = joint_params()
    meshes = []

    origin_box = trimesh.creation.box([0.03, 0.02, 0.01])
    origin_box.apply_transform(T_from_xyz_rpy([-0.01, 0, 0], [0, 0, 0]))
    meshes.append(origin_box)

    if add_joint:
        flip_axis = np.ones(revolute_count, dtype=bool)
        flip_index = np.zeros(revolute_count, dtype=bool)
        joint_meshes, joint_endpoints = render_revolute_joint_meshes(joints, T_world, params, flip_index=flip_index, flip_axis=flip_axis, verbose=True, joint_pos_only=True)
        meshes.extend(joint_meshes)
        link_meshes, link_names = render_link_visuals(visuals_by_link, T_world, add_joint=True, joints=joints, joint_endpoints=joint_endpoints)
        meshes.extend(link_meshes)
    else:
        meshes.extend(render_link_visuals(visuals_by_link, T_world, add_joint=False))

    trimesh.util.concatenate(meshes).export(args.out)
    print("Wrote", args.out)

if __name__ == "__main__":
    main()
