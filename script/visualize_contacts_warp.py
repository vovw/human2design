"""
Visualize a contact trajectory (and optionally an optimized hand design) with
NVIDIA Warp, exporting an animated USD file.

The contact-trajectory .npz must contain `contact_points` (T,2,3), `wrist_pos`
(T,3) and `wrist_rot` (T,3,3). With --ktree, the optimized design .npz saved by
ktree_rotbnt_offsetfix.py is loaded from data/<seq_dir>/ and rendered as an
articulated kinematic tree tracking the fingertip targets.

If the OakInk-v2 dataset is available (--oakink_dir), the manipulated object
meshes are rendered as well; otherwise they are skipped.

Example (synthetic trajectory + optimized design):
    python visualize_contacts_warp.py \
        --seq_name <design_file_name_without_npz> \
        --contact_file_path tools/synthetic_circle_square.npz \
        --ktree --save_usd contact_visualization.usd
"""
import numpy as np
import warp as wp
import warp.sim
import warp.sim.render
import trimesh
import os
import re
import argparse
import pickle
from scipy.spatial.transform import Rotation
from typing import List

from script.ktree_rotbnt_offsetfix import KinematicsTreeLearner
from script.script_utils import load_design, resolve_data_path
from design_gen.finger_gen_offset import FingerGen

def as_mesh(scene_or_mesh):
    """Convert scene or mesh to trimesh.Trimesh"""
    if isinstance(scene_or_mesh, trimesh.Scene):
        assert len(scene_or_mesh.geometry) != 0
        mesh = trimesh.util.concatenate(
            tuple(trimesh.Trimesh(vertices=g.vertices, faces=g.faces) for g in scene_or_mesh.geometry.values())
        )
    else:
        assert isinstance(scene_or_mesh, trimesh.Trimesh)
        mesh = scene_or_mesh
    return mesh

def load_obj_map(obj_prefix: str, obj_list: List[str]):
    """Load object meshes from the dataset"""
    res = {}
    for obj_id in obj_list:
        obj_filedir = os.path.join(obj_prefix, obj_id)
        candidate_list = [el for el in os.listdir(obj_filedir) if os.path.splitext(el)[-1] in [".obj", ".ply"]]
        assert len(candidate_list) == 1
        obj_filename = candidate_list[0]
        obj_filepath = os.path.join(obj_filedir, obj_filename)
        if os.path.splitext(obj_filename)[-1] == ".obj":
            mesh = as_mesh(trimesh.load_mesh(obj_filepath, process=False, skip_materials=True, force="mesh"))
        else:
            mesh = trimesh.load(obj_filepath, process=False, force="mesh")
        res[obj_id] = (mesh, obj_filepath)
    return res

@wp.kernel  # type: ignore
def update_body_positions(
    body_q: wp.array(dtype=wp.transform),  # type: ignore
    body_ids: wp.array(dtype=wp.int32),  # type: ignore
    positions: wp.array(dtype=wp.vec3),  # type: ignore
    rotations: wp.array(dtype=wp.quat)  # type: ignore
):
    tid = wp.tid()
    body_id = body_ids[tid]
    pos = positions[tid]
    rot = rotations[tid]
    body_q[body_id] = wp.transform(pos, rot)  # type: ignore

@wp.kernel  # type: ignore
def update_free_joint(
    joint_q: wp.array(dtype=wp.float32),  # type: ignore
    joint_start: wp.int32,  # type: ignore
    pos: wp.vec3,  # type: ignore
    rot: wp.quat  # type: ignore
):
    # Free joint has 7 DOF: [pos_x, pos_y, pos_z, quat_x, quat_y, quat_z, quat_w]
    joint_q[joint_start + 0] = pos[0]  # pos_x
    joint_q[joint_start + 1] = pos[1]  # pos_y
    joint_q[joint_start + 2] = pos[2]  # pos_z
    joint_q[joint_start + 3] = rot[0]  # quat_x
    joint_q[joint_start + 4] = rot[1]  # quat_y
    joint_q[joint_start + 5] = rot[2]  # quat_z
    joint_q[joint_start + 6] = rot[3]  # quat_w

@wp.kernel  # type: ignore
def update_revolute_joint_angles(
    joint_q: wp.array(dtype=wp.float32),  # type: ignore
    joint_ids: wp.array(dtype=wp.int32),  # type: ignore
    joint_angles: wp.array(dtype=wp.float32)  # type: ignore
):
    tid = wp.tid()
    joint_idx = joint_ids[tid]
    angle = joint_angles[tid]
    joint_q[joint_idx] = angle  # type: ignore

class ContactVisualizer:
    def __init__(self, seq_name, oakink_dir="data/OakInk-v2", seq_dir="ktree_rotbnt", contact_file_path=None, stage_path="contact_visualization.usd", load_ktree=False, device="cuda"):
        # split the seq_name with _seed and use the first part
        data_name = seq_name.split('_seed')[0]
        print(f"data_name: {data_name}")
        if contact_file_path is None:
            self.contact_file_path = os.path.join(resolve_data_path("oakink_contact_tip"), data_name + '.npz')
        else:
            self.contact_file_path = contact_file_path
        self.oakink_dir = os.path.join(os.path.dirname(__file__), "..", oakink_dir)
        self.stage_path = stage_path
        self.device = device

        # Load contact data
        self.contact_data = self.load_contact_data()

        # Automatically find the annotation file based on contact file name
        self.anno_file_path = self.find_annotation_file()

        # Load object data from dataset
        if self.anno_file_path:
            self.dataset_objects = self.load_dataset_objects()
        else:
            self.dataset_objects = None

        # Load kinematics tree results if requested
        self.ktree_data = None
        if load_ktree:
            self.ktree_data = self.load_ktree_data(seq_name, seq_dir)

        # Initialize Warp
        wp.init()
        try:
            wp.set_device(self.device)
            print(f"Warp device set to: {self.device}")
        except Exception as e:
            print(f"Warning: failed to set Warp device to {self.device}: {e}")

        # Don't create model and renderer immediately - wait until we have data
        self.model = None
        self.model_builder = None
        self.renderer = None

    def load_contact_data(self):
        """Load contact data from saved file"""
        print(f"Loading contact data from: {self.contact_file_path}")
        data = np.load(self.contact_file_path, allow_pickle=True)

        contact_points = data['contact_points']
        wrist_pos = data['wrist_pos']
        wrist_rot = data['wrist_rot']
        frame_id_list = data.get('frame_id_list', None)
        print(f"shapes: contact_points: {contact_points.shape}, wrist_pos: {wrist_pos.shape}, wrist_rot: {wrist_rot.shape}")

        if frame_id_list is None:
            frame_id_list = np.arange(len(contact_points))
            print(f"  WARNING: frame_id_list not found, using sequential frames")

        print(f"Loaded contact data: {len(contact_points)} frames")

        # Check if finger tip positions are available
        finger_tip_positions = data.get('finger_tip_positions', None)
        if finger_tip_positions is not None:
            print(f"  Including finger tip positions")

        return {
            'contact_points': contact_points,
            'wrist_pos': wrist_pos,
            'wrist_rot': wrist_rot,
            'frame_id_list': frame_id_list,
            'finger_tip_positions': finger_tip_positions,
        }

    def load_dataset_objects(self):
        """Load objects directly from the OakInk dataset"""
        if self.anno_file_path is None:
            print("No annotation file provided, skipping dataset object loading")
            return None

        print(f"Loading objects from dataset: {self.anno_file_path}")

        # Load annotation file
        with open(self.anno_file_path, 'rb') as f:
            anno = pickle.load(f)

        # Get object list and transformations
        obj_list = anno['obj_list']
        obj_transf = anno['obj_transf']

        # Get frame list (already at 60Hz from contact analysis)
        anno_frame_id_list = anno["mocap_frame_id_list"]  # 120Hz

        print(f"Found {len(obj_list)} objects in dataset")

        # Apply frame dropping to object transforms to match 60Hz contact data
        dropped_obj_transf = {}
        for obj_id in obj_list:
            if obj_id in obj_transf:
                if isinstance(obj_transf[obj_id], dict):
                    frame_ids = sorted(obj_transf[obj_id].keys())
                    dropped_frame_ids = frame_ids[::2]
                    dropped_obj_transf[obj_id] = {
                        frame_id: obj_transf[obj_id][frame_id]
                        for frame_id in dropped_frame_ids
                    }
                else:
                    dropped_obj_transf[obj_id] = obj_transf[obj_id][::2]

        # Load object meshes from dataset
        obj_mesh_dir = os.path.join(self.oakink_dir, "object_preview", "align_ds")
        obj_mesh_map = load_obj_map(obj_mesh_dir, obj_list)

        dataset_objects = {
            'obj_list': obj_list,
            'obj_mesh_map': obj_mesh_map,
            'obj_transf': dropped_obj_transf,
            'frame_id_list': anno_frame_id_list
        }

        print(f"Loaded {len(obj_mesh_map)} object meshes")

        return dataset_objects

    def load_ktree_data(self, seq_name, seq_dir="ktree_rotbnt"):
        """Load kinematics tree optimization results"""
        ktree_file = os.path.join(resolve_data_path(seq_dir), f"{seq_name}.npz")
        finger_gen = FingerGen(verbose=False)
        finger_gen.load_design(ktree_file, max_J=-1)

        joint_angles = finger_gen.joint_angles
        print(f"joint_angles 0: {np.array2string(joint_angles[0, :], formatter={'float_kind':lambda x: '%.3f' % x})}")

        if finger_gen.mimic_arr is None:
            finger_gen.mimic_arr = np.zeros(joint_angles.shape[1] - 1, dtype=bool)
        if np.sum(finger_gen.mimic_arr) is None:
            finger_gen.mimic_arr = np.zeros(joint_angles.shape[1] - 1, dtype=bool)
        is_mimic = np.sum(finger_gen.mimic_arr) > 0
        print(f"is_mimic: {is_mimic}, mimic_arr: {finger_gen.mimic_arr}")
        ktree_learner = KinematicsTreeLearner(finger_gen.joint_list, device="cpu", freeze_design=True, is_mimic=is_mimic, mimic_arr=finger_gen.mimic_arr)
        learner_joint_angles = load_design(ktree_learner, ktree_file, is_mimic=is_mimic)
        print(f"learner_joint_angles 0: {learner_joint_angles[0, :]}")
        pred, eff_angles, seg_ends, ranges, axes_list = ktree_learner.forward_mimic_with_segments(learner_joint_angles)
        print(f"eff_angles 0: {eff_angles[0, :]}")

        # Check if we have frame range information
        ktree_frames = joint_angles.shape[0]
        contact_frames = len(self.contact_data['contact_points'])

        print(f"  Loaded: {ktree_frames} frames, {np.sum(finger_gen.joint_list)} joints")

        if ktree_frames != contact_frames:
            print(f"  WARNING: Frame count mismatch ({ktree_frames} vs {contact_frames})")

        return {
            'joint_angles': eff_angles,
            'joint_list': finger_gen.joint_list,
            'link_lengths': finger_gen.link_lengths,
            'joint_quaternions': finger_gen.joint_quaternions,
            'ktree_frames': ktree_frames,
            'pre_link_lengths': finger_gen.pre_link_lengths,
        }

    def find_annotation_file(self):
        """Find the annotation file based on the contact file name"""
        # Extract the sequence identifier from the contact file name
        # Example: scene_01__A001++seq__07bb164dc3d3873d6389__2023-04-27-20-45-29_rh_contact.npz
        # Should find: scene_01__A001++seq__07bb164dc3d3873d6389__2023-04-27-20-45-29.pkl

        contact_filename = os.path.basename(self.contact_file_path)
        print(f"Looking for annotation file for: {contact_filename}")

        # Remove the suffix (_rh_contact.npz or _lh_contact.npz)
        if contact_filename.endswith('_rh_contact.npz'):
            base_name = contact_filename[:-15]  # Remove '_rh_contact.npz'
        elif contact_filename.endswith('_lh_contact.npz'):
            base_name = contact_filename[:-15]  # Remove '_lh_contact.npz'
        elif contact_filename.endswith('_contact.npz'):
            cut_location = re.search(r'_rh|_lh', contact_filename).start()
            base_name = contact_filename[:cut_location]
        else:
            print(f"Note: contact file is not an OakInk sequence, skipping object rendering: {contact_filename}")
            return None

        # Construct the annotation file path
        anno_filename = f"{base_name}.pkl"
        anno_file_path = os.path.join(self.oakink_dir, "anno_preview", anno_filename)

        if os.path.exists(anno_file_path):
            print(f"Found annotation file: {anno_file_path}")
            return anno_file_path
        else:
            print(f"Warning: Annotation file not found: {anno_file_path}")
            return None

    def transform_points_to_world(self, points_local, wrist_pos, wrist_rot):
        """Transform points from wrist frame to world frame"""
        points_world = []
        for i, (points, pos, rot) in enumerate(zip(points_local, wrist_pos, wrist_rot)):
            if len(points) > 0:
                # Transform back to world coordinates
                points_tensor = np.array(points, dtype=np.float32)
                pos_tensor = np.array(pos, dtype=np.float32)
                rot_tensor = np.array(rot, dtype=np.float32)

                # Handle both 4x4 transform matrix and 3x3 rotation matrix
                if rot_tensor.shape[-1] == 4:
                    # Full 4x4 transform matrix
                    rot_3x3 = rot_tensor[:3, :3]
                    translation = rot_tensor[:3, 3]
                    # Apply transform: R * p + t
                    points_world_frame = (rot_3x3 @ points_tensor.T).T + translation
                else:
                    # 3x3 rotation matrix (correct format)
                    # Apply transformation: R * p + t where t is the wrist position
                    points_world_frame = (rot_tensor @ points_tensor.T).T + pos_tensor

                points_world.append(points_world_frame)
            else:
                points_world.append(np.empty((0, 3)))
        return points_world

    def create_model_and_renderer(self):
        """Create the model and renderer once"""
        print("Creating model and renderer...")

        # Get data for the first frame to create the model
        contact_points = self.contact_data['contact_points'][0]
        wrist_pos = self.contact_data['wrist_pos'][0]
        wrist_rot = self.contact_data['wrist_rot'][0]
        print(f"shapes: contact_points: {contact_points.shape}, wrist_pos: {wrist_pos.shape}, wrist_rot: {wrist_rot.shape}")

        # Transform contact points and normals to world coordinates
        contact_points_world = self.transform_points_to_world([contact_points], [wrist_pos], [wrist_rot])[0]

        # Create new model builder
        print("Creating model builder...")
        self.model_builder = wp.sim.ModelBuilder()

        # Store body IDs for dynamic updates
        self.body_ids = []
        self.contact_body_ids = []
        self.wrist_body_id = None

        # Add contact points and vectors as dynamic bodies
        print("Adding contact points to renderer...")
        self.add_contact_points_to_renderer(contact_points_world)

        # Use dataset objects if available, otherwise use contact file objects
        if self.dataset_objects is not None:
            obj_id_list = self.dataset_objects['obj_list']
            obj_mesh_map = self.dataset_objects['obj_mesh_map']
            print(f"Adding {len(obj_id_list)} objects from dataset")
        else:
            print("No dataset objects provided, skipping object rendering")

        # Add object meshes as dynamic bodies
        if self.dataset_objects is not None:
            for obj_idx, obj_id in enumerate(obj_id_list):
                mesh, mesh_path = obj_mesh_map[obj_id]
                body_id = self.add_object_mesh_to_renderer(obj_id, mesh)
                if body_id is not None:
                    self.body_ids.append(body_id)
            print(f"  Added {len(self.body_ids)} object meshes")

        # Create articulation for hand kinematics (wrist + kinematics tree)
        self.model_builder.add_articulation()

        # Add wrist connected from a free joint
        self.add_wrist_indicator(wrist_pos)

        # Add kinematics tree if available (will be connected to wrist)
        if self.ktree_data is not None:
            print("  Adding kinematics tree")
            self.add_kinematics_tree_to_renderer()
            self.add_end_effector_spheres()

        # Build the model
        self.model = self.model_builder.finalize()
        print(f"Model built with {self.model.body_count} bodies")

        # Create renderer only after model is built
        self.renderer = wp.sim.render.SimRenderer(path=self.stage_path, model=self.model, scaling=15.0)

        # Create a state for rendering
        self.state = self.model.state()

    def render_frame(self, frame_idx, verbose=False):
        """Render a specific frame by updating all dynamic body positions"""
        if verbose and frame_idx % 1000 == 0:
            print(f"Rendering frame {frame_idx}...")

        # Use frame_id_list for all per-frame data
        frame_id_list = self.contact_data.get('frame_id_list', None)
        if frame_id_list is not None:
            frame_id = frame_id_list[frame_idx]
        else:
            frame_id = frame_idx
            if verbose and frame_idx == 0:
                print(f"  WARNING: frame_id_list missing, using sequential index")

        # Get wrist and contact data for this frame (already synced)
        contact_points = self.contact_data['contact_points'][frame_idx]
        wrist_pos = self.contact_data['wrist_pos'][frame_idx]
        wrist_rot = self.contact_data['wrist_rot'][frame_idx]

        # Use dataset objects if available
        if self.dataset_objects is not None:
            obj_id_list = self.dataset_objects['obj_list']
            obj_transf = self.dataset_objects['obj_transf']
            # For each object, use the transform at frame_id (no slicing, no frame dropping)
            frame_obj_transf = {}
            for obj_id in obj_id_list:
                if obj_id in obj_transf:
                    if isinstance(obj_transf[obj_id], dict):
                        if frame_id in obj_transf[obj_id]:
                            frame_obj_transf[obj_id] = obj_transf[obj_id][frame_id]
                    else:
                        if frame_id < len(obj_transf[obj_id]):
                            frame_obj_transf[obj_id] = obj_transf[obj_id][frame_id]
        else:
            frame_obj_transf = {}
            obj_id_list = []

        # Transform contact points and normals to world coordinates for this frame
        contact_points_world = self.transform_points_to_world([contact_points], [wrist_pos], [wrist_rot])[0]

        # Prepare all body updates
        all_body_ids = []
        all_positions = []
        all_rotations = []

        # Update object positions
        if len(self.body_ids) > 0 and self.dataset_objects is not None:
            for i, obj_id in enumerate(obj_id_list):
                if obj_id in frame_obj_transf and i < len(self.body_ids):
                    obj_transform = frame_obj_transf[obj_id]

                    # Extract position and rotation from transformation matrix
                    pos = obj_transform[:3, 3]
                    rot_matrix = obj_transform[:3, :3]

                    # Convert rotation matrix to quaternion using scipy
                    rotation = Rotation.from_matrix(rot_matrix)
                    quat = rotation.as_quat()  # [x, y, z, w] format
                    rot_quat = wp.quat(quat[0], quat[1], quat[2], quat[3])  # type: ignore

                    all_body_ids.append(self.body_ids[i])
                    all_positions.append(wp.vec3(pos[0], pos[1], pos[2]))  # type: ignore
                    all_rotations.append(rot_quat)

        # Update contact point positions
        if len(self.contact_body_ids) > 0 and len(contact_points_world) > 0:
            num_contacts = min(len(self.contact_body_ids), len(contact_points_world))
            for i in range(num_contacts):
                point = contact_points_world[i]
                all_body_ids.append(self.contact_body_ids[i])
                all_positions.append(wp.vec3(point[0], point[1], point[2]))
                all_rotations.append(wp.quat_identity())  # No rotation for contact points

        if self.ktree_data is not None:
            # Check if we have kinematics tree data for this frame
            ktree_frames = self.ktree_data.get('ktree_frames', len(self.ktree_data['joint_angles']))

            if frame_idx < ktree_frames:
                joint_angles = wp.array(self.ktree_data['joint_angles'][frame_idx], dtype=wp.float32, device=self.device)  # [total_joints]

                wp.launch(
                    kernel=update_revolute_joint_angles,
                    dim=len(joint_angles),
                    inputs=[self.state.joint_q, self.ktree_joint_indices, joint_angles]
                )

            else:
                if verbose and frame_idx == 0:
                    print(f"  Skipping kinematics tree update (beyond ktree data range)")

        # Update wrist free joint position and rotation
        if hasattr(self, 'wrist_joint_start') and hasattr(self, 'wrist_joint_end'):
            # Convert wrist rotation matrix to quaternion
            wrist_rot_matrix = np.array(wrist_rot, dtype=np.float32)
            rotation = Rotation.from_matrix(wrist_rot_matrix)
            wrist_quat = rotation.as_quat()  # [x, y, z, w] format

            # Create Warp arrays for wrist joint update
            wrist_pos_wp = wp.vec3(wrist_pos[0], wrist_pos[1], wrist_pos[2])
            wrist_rot_wp = wp.quat(wrist_quat[0], wrist_quat[1], wrist_quat[2], wrist_quat[3])

            # Update wrist free joint
            wp.launch(
                kernel=update_free_joint,
                dim=1,
                inputs=[self.state.joint_q, self.wrist_joint_start, wrist_pos_wp, wrist_rot_wp]
            )

        wp.sim.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, None, self.state)

        # Print FK debug for first and last frames
        if verbose and (frame_idx == 0 or frame_idx == len(self.contact_data['contact_points']) - 1 or (self.ktree_data is not None and frame_idx == len(self.ktree_data['joint_angles']) - 1)):
            print(f"\n=== Frame {frame_idx} Forward Kinematics Debug ===")

            # Get wrist transform
            wrist_pos_world = wp.transform_get_translation(self.state.body_q.numpy()[self.wrist_body_id])
            wrist_rot_world = wp.transform_get_rotation(self.state.body_q.numpy()[self.wrist_body_id])
            wrist_rot_world_np = np.array([wrist_rot_world.x, wrist_rot_world.y, wrist_rot_world.z, wrist_rot_world.w])
            rot = Rotation.from_quat(wrist_rot_world_np)
            wrist_rot_matrix = rot.as_matrix()

            # Root end effector position
            root_ee_pos_world = wp.transform_get_translation(self.state.body_q.numpy()[self.root_ee_body_id])
            root_ee_pos_local = np.dot(wrist_rot_matrix.T, root_ee_pos_world - wrist_pos_world)
            print(f"  Root ee body pose (wrist local): {root_ee_pos_local}")

            # Print branch end effector positions
            if hasattr(self, 'finger_tip_body_ids'):
                ee_pos = np.zeros([2, 3])
                for i, body_id in enumerate(self.finger_tip_body_ids):
                    body_pos_world = wp.transform_get_translation(self.state.body_q.numpy()[body_id])
                    body_pos_local = np.dot(wrist_rot_matrix.T, body_pos_world - wrist_pos_world)
                    ee_pos[i, :] = body_pos_local
                    print(f"  Branch {i+1} EE pose (wrist local): {body_pos_local}")
                print(f"  End effector distance: {np.linalg.norm(ee_pos[0, :] - ee_pos[1, :]):.4f}")

                # Debug ktree vs warp comparison
                if self.ktree_data is not None and frame_idx < len(self.ktree_data['joint_angles']):
                    ktree_joint_angles = self.ktree_data['joint_angles'][frame_idx]
                    print(f"  Ktree joint angles: {ktree_joint_angles}")
                    print(f"  Warp joint angles: {[self.state.joint_q.numpy()[idx] for idx in self.ktree_joint_indices.numpy()]}")
                    print(f"  Joint quaternions: {self.ktree_data['joint_quaternions']}")
                    print(f"  Link lengths: {self.ktree_data['link_lengths']}")

                    # Print contact points target for comparison
                    contact_points_local = contact_points  # Should be in wrist local frame
                    print(f"  Target contact points (wrist local): {contact_points_local}")
                    print(f"  Warp EE poses: {ee_pos}")
                    print(f"  Target vs Warp error: {np.linalg.norm(ee_pos - contact_points_local[:2]):.6f}")

        # Update all body positions using kernel
        if all_body_ids:
            # Create Warp arrays
            body_ids_array = wp.array(all_body_ids, dtype=wp.int32, device=self.device)
            positions_array = wp.array(all_positions, dtype=wp.vec3, device=self.device)
            rotations_array = wp.array(all_rotations, dtype=wp.quat, device=self.device)

            # Update body positions using kernel
            wp.launch(
                kernel=update_body_positions,
                dim=len(all_body_ids),
                inputs=[self.state.body_q, body_ids_array, positions_array, rotations_array]
            )

        # Render the frame with proper timing
        sim_time = frame_idx * 0.01

        self.renderer.begin_frame(sim_time)
        self.renderer.render(self.state)
        self.renderer.end_frame()

    def add_contact_points_to_renderer(self, contact_points_world):
        """Add contact points and normal vectors to the renderer as dynamic bodies"""
        if len(contact_points_world) > 0:
            print(f"  Adding {len(contact_points_world)} contact points")
            # Add contact points as small spheres
            for i, point in enumerate(contact_points_world):
                # Create a dynamic body for the contact point
                body_id = self.model_builder.add_body(
                    origin=wp.transform(wp.vec3(point[0], point[1], point[2]), wp.quat_identity())
                )
                self.contact_body_ids.append(body_id)

                # Create a small sphere at contact point
                sphere_radius = 0.005
                self.model_builder.add_shape_sphere(
                    body=body_id,
                    pos=wp.vec3(0.0, 0.0, 0.0),  # Relative to body origin
                    radius=sphere_radius,
                    density=0.0,  # Static mass
                )

    def add_wrist_indicator(self, wrist_pos):
        """Add wrist position indicator as root of articulation"""
        # Create the wrist body as root of articulation (parent = -1)
        self.wrist_body_id = self.model_builder.add_body(
            origin=wp.transform_identity()
        )

        # Add a sphere at wrist position
        self.model_builder.add_shape_sphere(
            body=self.wrist_body_id,
            pos=wp.vec3(0.0, 0.0, 0.0),  # Relative to body origin
            radius=0.008,
            density=0.0,  # Static mass
        )

        self.wrist_joint_start = (self.model_builder.joint_coord_count)
        # add a free joint to the wrist
        self.wrist_joint_id = self.model_builder.add_joint_free(
            parent=-1,
            child=self.wrist_body_id,
            parent_xform=wp.transform_identity(),  # Start at identity, will be updated via joint state
            child_xform=wp.transform_identity(),
        )
        self.wrist_joint_end = (self.model_builder.joint_coord_count)

    def analyze_contact_data(self):
        """Analyze contact data statistics"""
        contact_points = self.contact_data['contact_points']

        # Count frames with contacts
        frames_with_contact = sum(1 for points in contact_points if len(points) > 0)
        contact_counts = [len(points) for points in contact_points]
        max_contacts = max(contact_counts)
        max_contact_frame = contact_counts.index(max_contacts)

        print(f"Contact analysis: {len(contact_points)} frames, {frames_with_contact} with contacts ({frames_with_contact/len(contact_points)*100:.1f}%)")

        return max_contact_frame

    def add_object_mesh_to_renderer(self, obj_id, mesh):
        """Add object mesh directly to the renderer as a static body (no dynamics, just transforms)"""
        try:
            print(f"    Adding mesh for object: {obj_id}")

            # Get vertices and faces from the mesh
            vertices = mesh.vertices.astype(np.float32)
            faces = mesh.faces.astype(np.int32).flatten()

            warp_mesh = wp.sim.Mesh(vertices, faces)

            body_id = self.model_builder.add_body(
                origin=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
            )

            self.model_builder.add_shape_mesh(
                body=body_id,
                mesh=warp_mesh,
                density=0.0,  # Static (no dynamics)
            )
            print(f"    Mesh shape added successfully")
            return body_id
        except Exception as e:
            print(f"Warning: Could not add object mesh {obj_id}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def add_kinematics_tree_to_renderer(self):
        """Add kinematics tree visualization to the renderer using proper joints"""
        if self.ktree_data is None:
            return

        joint_list = self.ktree_data['joint_list']
        link_lengths = self.ktree_data['link_lengths']
        joint_quaternions = self.ktree_data['joint_quaternions']
        pre_link_lengths = self.ktree_data.get('pre_link_lengths', np.zeros(len(joint_list)))

        # Store joint indices for updates
        self.ktree_joint_indices = []
        self.ktree_body_ids = []  # Store body IDs for debugging

        # Use the existing wrist body as the root
        assert self.wrist_body_id is not None, "No wrist body found! Cannot create kinematics tree."

        print(f"  Joint list: {joint_list}")
        print(f"  Link lengths: {link_lengths}")
        print(f"  Joint quaternions shape: {joint_quaternions.shape}")

        # Create bodies and joints for each link in the tree
        total_joints = np.sum(joint_list)
        print(f"  Total joints: {total_joints}")

        # Root chain (first joint_list[0] joints)
        root_parent_body = self.wrist_body_id
        print(f"  Root parent body: {root_parent_body}")

        # Pre-link for root: apply orientation and translate -pre_len along X before first revolute
        if joint_list[0] > 0 and pre_link_lengths[0] > 0:
            pre_len = float(pre_link_lengths[0])
            pre_body = self.model_builder.add_body(origin=wp.transform_identity())
            # Box extending along -X in the oriented frame
            self.model_builder.add_shape_box(
                body=pre_body,
                pos=wp.vec3(pre_len * 0.5, 0.0, 0.0),
                hx=pre_len * 0.5,
                hy=0.002,
                hz=0.002,
                density=0.0,
            )
            root_first_quat = joint_quaternions[0]
            parent_xform_pre = wp.transform(
                wp.vec3(0.0, 0.0, 0.0),
                wp.quat(root_first_quat[0], root_first_quat[1], root_first_quat[2], root_first_quat[3])
            )
            self.model_builder.add_joint_fixed(
                parent=root_parent_body,
                child=pre_body,
                parent_xform=parent_xform_pre,
                child_xform=wp.transform(wp.vec3(pre_len, 0.0, 0.0), wp.quat_identity()),
            )
            # Subsequent joints should attach to this pre-link body
            root_parent_body = pre_body

        for i in range(joint_list[0]):
            link_length = link_lengths[i]

            body_id = self.model_builder.add_body(
                origin=wp.transform_identity()  # Use identity transform, positioning handled by joints
            )
            self.ktree_body_ids.append(body_id)  # Store for debugging

            # Add box shape for the link
            self.model_builder.add_shape_box(
                body=body_id,
                pos=wp.vec3(link_length * 0.5, 0.0, 0.0),
                hx=link_length * 0.5,
                hy=0.002,
                hz=0.002,
                density=0.0,  # Static mass
            )

            axis = wp.vec3(0.0, 0.0, 1.0)

            # Set up joint transforms to match ktree optimization
            # In ktree: joint_orientation -> joint_angle_rotation -> translation
            # In Warp: parent_xform -> joint_rotation -> child_xform
            joint_quat = joint_quaternions[i]      # [x, y, z, w]

            # orientation only (unless pre-link handled orientation already)
            if i == 0 and pre_link_lengths[0] > 0:
                parent_xform = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
            else:
                parent_xform = wp.transform(
                    wp.vec3(0.0, 0.0, 0.0),
                    wp.quat(joint_quat[0], joint_quat[1], joint_quat[2], joint_quat[3])
                )

            # pure X translation (Warp will rotate this by parent_xform)
            child_xform = wp.transform(wp.vec3(link_length, 0.0, 0.0), wp.quat_identity())

            self.ktree_joint_indices.append(self.model_builder.joint_coord_count)
            joint_id = self.model_builder.add_joint_revolute(
                parent=root_parent_body,
                child=body_id,
                axis=wp.vec3(axis[0], axis[1], axis[2]),
                parent_xform=parent_xform,
                child_xform=child_xform,
                limit_lower=-np.pi,
                limit_upper=np.pi,
                target_ke=0.0,
                target_kd=0.0,
                limit_ke=1e5,
                limit_kd=1.0,
            )

            root_parent_body = body_id  # Update parent for next joint

        # add a fixed joint and a sphere here
        body_id = self.model_builder.add_body(
            origin=wp.transform_identity()
        )
        self.model_builder.add_shape_sphere(
            body=body_id,
            pos=wp.vec3(0.0, 0.0, 0.0),
            radius=0.002,
            density=0.0,  # Static
        )
        self.model_builder.add_joint_fixed(
            parent=root_parent_body,
            child=body_id,
            parent_xform=wp.transform_identity(),
            child_xform=wp.transform_identity(),
        )
        self.root_ee_body_id = body_id
        root_parent_body = body_id

        # Helper function to create a branch
        def create_branch(branch_start, num_joints, parent_body, branch_name, branch_idx):
            print(f"  Creating {branch_name} with {num_joints} joints, starting from parent body {parent_body}")

            # Pre-link for this branch: apply orientation and translate -pre_len along X before first revolute
            if num_joints > 0 and pre_link_lengths[branch_idx] > 0:
                pre_len = float(pre_link_lengths[branch_idx])
                pre_body = self.model_builder.add_body(origin=wp.transform_identity())
                self.model_builder.add_shape_box(
                    body=pre_body,
                    pos=wp.vec3(pre_len * 0.5, 0.0, 0.0),
                    hx=pre_len * 0.5,
                    hy=0.002,
                    hz=0.002,
                    density=0.0,
                )
                first_idx = branch_start
                first_quat = joint_quaternions[first_idx]
                parent_xform_pre = wp.transform(
                    wp.vec3(0.0, 0.0, 0.0),
                    wp.quat(first_quat[0], first_quat[1], first_quat[2], first_quat[3])
                )
                self.model_builder.add_joint_fixed(
                    parent=parent_body,
                    child=pre_body,
                    parent_xform=parent_xform_pre,
                    child_xform=wp.transform(wp.vec3(pre_len, 0.0, 0.0), wp.quat_identity()),
                )
                # Subsequent joints in this branch attach to pre-link body
                parent_body = pre_body

            for i in range(num_joints):
                idx = branch_start + i
                link_length = link_lengths[idx]

                body_id = self.model_builder.add_body(
                    origin=wp.transform_identity()  # Use identity transform, positioning handled by joints
                )
                self.ktree_body_ids.append(body_id)  # Store for debugging

                # Add box shape for the link
                self.model_builder.add_shape_box(
                    body=body_id,
                    pos=wp.vec3(link_length * 0.5, 0.0, 0.0),
                    hx=link_length * 0.5,
                    hy=0.002,
                    hz=0.002,
                    density=0.0,  # Static mass
                )

                # Create revolute joint
                axis = wp.vec3(0.0, 0.0, 1.0)

                # Set up joint transforms to match ktree optimization
                joint_quat = joint_quaternions[idx]  # [x, y, z, w]

                # orientation only (unless pre-link handled orientation already)
                if i == 0 and pre_link_lengths[branch_idx] > 0:
                    parent_xform = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
                else:
                    parent_xform = wp.transform(
                        wp.vec3(0.0, 0.0, 0.0),
                        wp.quat(joint_quat[0], joint_quat[1], joint_quat[2], joint_quat[3])
                    )

                # pure X translation (Warp will rotate this by parent_xform)
                child_xform = wp.transform(wp.vec3(link_length, 0.0, 0.0), wp.quat_identity())

                self.ktree_joint_indices.append(self.model_builder.joint_coord_count)
                joint_id = self.model_builder.add_joint_revolute(
                    parent=parent_body,
                    child=body_id,
                    axis=wp.vec3(axis[0], axis[1], axis[2]),
                    parent_xform=parent_xform,
                    child_xform=child_xform,
                    limit_lower=-np.pi,
                    limit_upper=np.pi,
                    target_ke=0.0,
                    target_kd=0.0,
                    limit_ke=1e5,
                    limit_kd=1.0,
                )

                parent_body = body_id  # Update parent for next joint in this branch

        # Create branches - both start from the end of the root chain
        self.end_effector_body_ids = []
        create_branch(joint_list[0], joint_list[1], root_parent_body, "Branch 1", branch_idx=1)
        self.end_effector_body_ids.append(self.ktree_body_ids[-1])
        create_branch(joint_list[0] + joint_list[1], joint_list[2], root_parent_body, "Branch 2", branch_idx=2)
        self.end_effector_body_ids.append(self.ktree_body_ids[-1])

        self.ktree_joint_indices = wp.array(self.ktree_joint_indices, dtype=wp.int32)

        print(f"  Added {len(self.ktree_joint_indices)} joints to kinematics tree")
        print(f"  Root joint ID: {self.wrist_joint_id}")

    def add_end_effector_spheres(self):
        """Add spheres at the end of the kinematics tree"""
        # Get the last two bodies (end effectors) from the kinematics tree
        self.finger_tip_body_ids = []
        for i, body_id in enumerate(self.end_effector_body_ids):
            # Add sphere shape to the end effector body
            this_body_id = self.model_builder.add_body(
                origin=wp.transform_identity()
            )
            self.model_builder.add_shape_sphere(
                body=this_body_id,
                pos=wp.vec3(0.0, 0.0, 0.0),
                radius=0.002,
                density=0.0,  # Static
            )
            self.model_builder.add_joint_fixed(
                parent=body_id,
                child=this_body_id,
                parent_xform=wp.transform_identity(),
                child_xform=wp.transform_identity(),
            )
            self.finger_tip_body_ids.append(this_body_id)

def main():
    parser = argparse.ArgumentParser(description='Visualize contact data with Warp')
    parser.add_argument('--seq_name', type=str, required=True, help='Design/sequence name; with --ktree, the design .npz file name (without extension) in data/<seq_dir>/')
    parser.add_argument('--oakink_dir', type=str, default='data/OakInk-v2', help='Path to OakInk dataset directory (optional, for object meshes)')
    parser.add_argument('--contact_file_path', type=str, default=None, help='Path to contact data file (default: data/oakink_contact_tip/<seq_name before _seed>.npz)')
    parser.add_argument('--start_frame', type=int, default=0, help='Start frame (default: 0)')
    parser.add_argument('--end_frame', type=int, default=-1, help='End frame (default: all frames)')
    parser.add_argument('--save_usd', type=str, default='contact_visualization.usd', help='Path to save USD file')
    parser.add_argument('--seq_dir', type=str, default='ktree_rotbnt', help='Design directory: bare name under data/, or a path')
    parser.add_argument('--ktree', action='store_true', help='Load and visualize the optimized kinematic tree')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use for rendering')

    args = parser.parse_args()

    # Create visualizer
    visualizer = ContactVisualizer(args.seq_name, args.oakink_dir, args.seq_dir, args.contact_file_path, args.save_usd, load_ktree=args.ktree, device=args.device)

    # Analyze data
    max_contact_frame = visualizer.analyze_contact_data()

    # Determine frame range with synchronization
    contact_frames = len(visualizer.contact_data['contact_points'])
    if visualizer.dataset_objects is not None:
        dataset_frames = len(visualizer.dataset_objects['frame_id_list'])
        total_frames = min(contact_frames, dataset_frames)
        if contact_frames != dataset_frames:
            print(f"  WARNING: Frame count mismatch ({contact_frames} vs {dataset_frames})")
    else:
        total_frames = contact_frames

    # If kinematics tree data is available, check if we need to limit the frame range
    if visualizer.ktree_data is not None:
        ktree_frames = visualizer.ktree_data.get('ktree_frames', len(visualizer.ktree_data['joint_angles']))
        if ktree_frames < total_frames:
            print(f"  WARNING: Limiting to {ktree_frames} frames (ktree data range)")
            total_frames = min(total_frames, ktree_frames)

    start_frame = args.start_frame if args.start_frame > 0 else 0
    end_frame = args.end_frame if args.end_frame > 0 else total_frames

    print(f"Rendering {end_frame - start_frame} frames ({start_frame} to {end_frame-1})")

    # Create the model and renderer once
    visualizer.create_model_and_renderer()

    # Render each frame in the sequence
    for frame_idx in range(start_frame, end_frame):
        visualizer.render_frame(frame_idx)

    # Save the USD file
    visualizer.renderer.save()
    print(f"Saved visualization to {args.save_usd}")

if __name__ == "__main__":
    main()
