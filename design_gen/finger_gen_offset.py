import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from numpy.linalg import norm
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from design_gen import treemesh_gen as tg
from design_gen.collision_check import CollisionCheck
from design_gen.utils import *
from script.ktree_rotbnt_offsetfix import KinematicsTreeLearner
from script.motors import MotorSpec, add_motor_arg, get_motor
from script.script_utils import (get_sin_tau_parent, load_design,
                                 rotation_6d_to_matrix)


class FingerGen:
    def __init__(self, verbose=False, motor=None):
        self.verbose = verbose
        # Actuator profile driving the printable joint geometry. A design
        # loaded from disk overrides this with the profile it was optimized
        # for, unless one was passed explicitly here.
        self._motor_override = motor is not None
        self.motor = motor if isinstance(motor, MotorSpec) else get_motor(motor)
        self.reset_params()
    
    def reset_params(self):
        self.link_parents = {}
        self.non_valid_count = 0
        self.angle_diff_list = []
        self.prev_major_name = None
        self.prev_minor_name = None
        self.collision_check = CollisionCheck(verbose=self.verbose)

    def load_design_from_model(self, model: KinematicsTreeLearner, joint_angles: np.ndarray):
        if not self._motor_override:
            self.motor = model.motor
        self.link_lengths = model.link_lengths.detach().cpu().numpy()
        self.joint_list = model.joint_list
        self.mimic_arr = model.mimic_arr.detach().cpu().numpy()
        self.mimic_offset = model.mimic_offset.detach().cpu().numpy().flatten()
        self.mimic_nonmajor_offset = model.mimic_nonmajor_offset.detach().cpu().numpy().flatten()
        self.mimic_k = model.mimic_k.detach().cpu().numpy().flatten()
        self.mimic_k_res = model.mimic_k_res.detach().cpu().numpy().flatten()
        self.sin_tau = model.sin_tau.detach().cpu().numpy().flatten()
        self.axes_list = model.axes_list.detach().cpu().numpy()
        self.pre_link_lengths = model.pre_link_lengths.detach().cpu().numpy()
        self.joint_angles = joint_angles
        self.J = model.joint_list.sum()

        self.joint_projected_R = model.joint_projected_R.detach().cpu().numpy()
        
        joint_orientations = model.joint_orientations.detach().cpu().numpy().astype(np.float64)
        joint_quaternions = [None] * self.J
        # Rotation from ktree (Z-up) to visual (Warp Y-up, with empirical mapping)
        for j in range(self.J):
            joint_6d = joint_orientations[j]
            # Convert 6D to rotation matrix
            R_joint = rotation_6d_to_matrix(torch.from_numpy(joint_6d).unsqueeze(0)).squeeze(0).numpy().astype(np.float64)
            # Convert rotation matrix to quaternion
            rot = R.from_matrix(R_joint)
            quat = rot.as_quat()  # [x, y, z, w] format
            # Compose with visual transform
            joint_quaternions[j] = quat
            q = R.from_matrix(model.joint_projected_R[j].detach().cpu().numpy().astype(np.float64)).as_quat()
            joint_quaternions[j] = q
        self.joint_quaternions = np.array(joint_quaternions).astype(np.float32)
        self.reset_params()

    def load_design(self, input_file, max_J=3):
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(curr_dir, input_file)
        if self.verbose:
            print(f"Loading design from: {file_path}")

        data = np.load(file_path, allow_pickle=True)
        if not self._motor_override and 'motor' in data.files:
            raw = data['motor']
            name = str(raw.item() if getattr(raw, 'ndim', 0) == 0 else raw)
            if name and name != 'None':
                self.motor = get_motor(name)
        if self.verbose:
            print(f"Actuator: {self.motor.summary()}")
        self.link_lengths = data['link_lengths']
        self.joint_list = data['joint_list']
        self.mimic_arr = data['mimic_arr']
        self.mimic_offset = data['mimic_offset'].flatten()
        self.mimic_nonmajor_offset = data['mimic_nonmajor_offset'].flatten()
        self.mimic_k = data['mimic_k'].flatten()
        self.pre_link_lengths = data['pre_link_lengths']
        self.joint_quaternions = data['joint_quaternions']
        self.joint_angles = data['joint_angles']
        self.J = max_J if max_J > 1 else self.joint_angles.shape[0]

        np.set_printoptions(precision=5, suppress=True)
        if self.verbose:
            print(f"Loaded data: J: {self.J}")
            print(f"Link lengths: {self.link_lengths}, size: {self.link_lengths.shape}")
            print(f"Joint list: {self.joint_list}, size: {self.joint_list.shape}")
            print(f"Joint quaternions: {self.joint_quaternions}, size: {self.joint_quaternions.shape}")
            print(f"Mimic arr: {self.mimic_arr}, size: {self.mimic_arr.shape}")
            print(f"Mimic offset: {self.mimic_offset}, size: {self.mimic_offset.shape}")
            print(f"Mimic nonmajor offset: {self.mimic_nonmajor_offset}, size: {self.mimic_nonmajor_offset.shape}")
            print(f"Mimic k: {self.mimic_k}, size: {self.mimic_k.shape}")
            print(f"Pre-link lengths: {self.pre_link_lengths}, size: {self.pre_link_lengths.shape}")
            print(f"Joint angles 0: {self.joint_angles[0, :]}, size: {self.joint_angles.shape}")
            print(f"Joint angle mins: {np.min(self.joint_angles, axis=0)}")
            print(f"Joint angle maxs: {np.max(self.joint_angles, axis=0)}")

    def init_bennett_rand(self, b, m, p0, u0, p1, u1, p3, q, rand_num=24):
        """
        Return candidates X of shape (rand_num*4, 9): rows are [p2(3), u2(3), u3(3)].
        We sample p2 on the ring (center p1, radius a=|m|b) by rotating a*n12 about u1 by qi,
        and for each qi we try both ± for the Bennett axis turns that form u2 and u3.
        """
        u0 = unit(u0)
        u1 = unit(u1)
        a  = b * np.abs(m)

        # Bennett twist between u0 and u1
        tau01 = angle_between(u0, u1)
        s = np.sin(tau01) / (np.abs(m) + 1e-8)
        if abs(s) > 1.0 + 1e-6:
            raise ValueError(f"Infeasible Bennett {s:.6g}: need |m| >= sin(tau01)={np.sin(tau01):.6g}, got m={m}")
        tau12 = float(np.arcsin(np.clip(s, -1.0, 1.0)))

        n01 = unit(np.cross(u0, u1))
        # direction on ring plane (⊥ u1)
        n12 = unit(n01 - np.dot(n01, u1) * u1)
        # across the quadrilateral
        n30 = unit(p3 - p0)

        # sample ring angles around u1
        rand_q = np.linspace(q - np.pi, q + np.pi, rand_num, endpoint=False)

        p2s, u2s, u3s = [], [], []
        for qi in rand_q:
            # p2 on the ring
            p2 = rot_about_axis(u1, qi) @ (-a * n12) + p1

            # both sign branches (independent) for u2 and u3
            for sgn in (+1.0, -1.0):
                # base u2 from rotating u1 by ±tau12 around n12, then spin by qi around u1
                u2_base = unit(rot_about_axis(n12, -sgn * tau12) @ u1)
                u2 = unit(rot_about_axis(u1, qi) @ u2_base)

                # u3 from rotating u0 by ±tau12 around n30
                u3 = unit(rot_about_axis(n30,  sgn * tau12) @ u0)

                p2s.append(p2)
                u2s.append(u2)
                u3s.append(u3)

        p2s = np.stack(p2s, axis=0)
        u2s = np.stack(u2s, axis=0)
        u3s = np.stack(u3s, axis=0)
        X = np.concatenate([p2s, u2s, u3s], axis=1)  # (rand_num*4, 9)
        return X

    
    def bennett_residual_fix(self, x, p0, u0, p1, u1, p3, b_given, c_given):
        """
        Unknowns x = [p2(3), u2(3), u3(3)]
        p0,u0, p1,u1, p3 are fixed joint points/axes. a=c_given, b=b_given.
        Enforce Bennett with *point edges* and twist equalities.
        """
        a = float(c_given); b = float(b_given)

        # unpack; normalize directions inside residual
        p2 = x[0:3]
        u2 = x[3:6]; n2 = np.linalg.norm(u2); u2 = u2 / (n2 + 1e-12)
        u3 = x[6:9]; n3 = np.linalg.norm(u3); u3 = u3 / (n3 + 1e-12)

        # edge vectors between JOINT POINTS (what you want)
        e21 = p2 - p1         # should be length a, ⟂ u1,u2
        e23 = p2 - p3         # should be length b, ⟂ u2,u3
        e30 = p3 - p0         # should be length a, ⟂ u3,u0
        # (optional) e01 = p1 - p0  # should be length b, ⟂ u0,u1  (usually already true)

        # helper: sines/cosines of twists from axes (stable)
        def sin_tau(a_, b_): return np.linalg.norm(np.cross(a_, b_))
        def cos_tau(a_, b_): return float(np.dot(a_, b_))

        s01, c01 = sin_tau(u0,u1), cos_tau(u0,u1)
        s12, c12 = sin_tau(u1,u2), cos_tau(u1,u2)
        s23, c23 = sin_tau(u2,u3), cos_tau(u2,u3)
        s30, c30 = sin_tau(u3,u0), cos_tau(u3,u0)

        # --- residuals, scaled to ~O(1) ---

        # orthogonality of edges to their adjacent axes
        r_orth = np.array([
            np.dot(e21, u1), np.dot(e21, u2),
            np.dot(e23, u2), np.dot(e23, u3),
            np.dot(e30, u3), np.dot(e30, u0),
            # optional: np.dot(e01, u0), np.dot(e01, u1),
        ]) / max(a, b, 1e-6)   # normalize by a/b scale

        # edge lengths
        r_len = np.array([
            (np.linalg.norm(e21) - a) / max(a, 1e-9),
            (np.linalg.norm(e23) - b) / max(b, 1e-9),
            (np.linalg.norm(e30) - a) / max(a, 1e-9),
            # optional: (np.linalg.norm(e01) - b)/max(b,1e-9),
        ])

        # opposite twists equal (use both sine and cosine)
        r_twist = np.array([
            s01 - s23, c01 - c23,
            s12 - s30, c12 - c30,
        ])

        # Bennett ratio without division
        r_ratio = np.array([ b * s12 - a * s01 ])

        # unit-norm tethers
        r_unorm = np.array([ n2 - 1.0, n3 - 1.0 ]) * 0.2  # small weight

        # weights (gentle; solver will balance)
        w_orth, w_len, w_twist, w_ratio = 1.0, 3.0, 1.0, 2.0

        return np.concatenate([
            w_orth * r_orth,
            w_len  * r_len,
            w_twist* r_twist,
            w_ratio* r_ratio,
            r_unorm
    ])

    def joint_frames_from_axes(self, ax0, ax1, ax2, ax3, R_init=None):
        axes = [ax0, ax1, ax2, ax3]
        Ts_world = []

        # ----- Joint 0: orient z to u0, x = world+X projected to ⟂z -----
        p0, u0 = axes[0]
        z0 = unit(u0)
        x0 = plane_x_from_worldX(z0)
        y0 = np.cross(z0, x0)
        R0 = np.stack([x0, y0, z0], axis=1)

        T0 = np.eye(4)
        T0[:3, :3] = R0
        T0[:3, 3]  = np.asarray(p0, float)
        Ts_world.append(T0)

        # prev_R will be the absolute rotation of the previous joint
        prev_R = R0

        # ----- Joints 1..3 -----
        for i in range(1, 4):
            p, u = axes[i]
            p = np.asarray(p, float)
            z = unit(u)

            if i == 1 and R_init is not None:
                # Child absolute rotation = R_init @ parent_abs
                Rm = np.asarray(R_init, float) @ prev_R
                z_from = Rm[:, 2]
                if not np.allclose(z_from, z, atol=1e-6):
                    print("WARNING: R_init @ R0 z != u1; falling back to continuity.")
                    # fall back to continuity below
                    Rm = None
            else:
                Rm = None

            if Rm is None:
                # Continuity: start from previous +X in world and project into ⟂z
                x_seed = prev_R[:, 0]
                x_proj = x_seed - np.dot(x_seed, z) * z
                if np.linalg.norm(x_proj) < 1e-9:
                    p_prev = np.asarray(axes[(i - 1) % 4][0], float)
                    v = p_prev - p
                    x_proj = v - np.dot(v, z) * z
                x = unit(x_proj)
                y = np.cross(z, x)
                if np.linalg.norm(y) < 1e-12:
                    seed = np.array([1., 0., 0.]) if abs(z[0]) < 0.9 else np.array([0., 1., 0.])
                    x = unit(seed - np.dot(seed, z) * z)
                    y = np.cross(z, x)
                p_next = np.asarray(axes[(i + 1) % 4][0], float)
                if np.dot(x, p_next - p) < 0:
                    x = -x; y = -y
                Rm = np.stack([x, y, z], axis=1)

            Ti = np.eye(4)
            Ti[:3, :3] = Rm
            Ti[:3, 3]  = p
            Ts_world.append(Ti)
            prev_R = Rm

        return Ts_world

    def bennett_to_stl(self, info, flip_arr=None, flip_axis=None, skip_ids=[], link_id0=0, branch_id=1):
        joints = []
        link_names = [f"link_b{branch_id}_{i}" for i in range(4)]
        T_world = {}  # world frames for links == joint frames

        for i in range(4):
            T_i = info[i]
            T_world[link_names[i]] = T_i

            joints.append({
                'name':   f'joint_b{branch_id}_{i}',
                'parent': link_names[i],
                'child':  link_names[(i + 1) % 4],
                'type':   'revolute',
                'xyz':    np.zeros(3),           # <<< identity in parent link frame
                'rpy':    np.zeros(3),           # <<< identity in parent link frame
                'axis':   np.array([0.0, 0.0, 1.0]),  # z is hinge axis in joint-local frame
            })
            self.link_parents[link_names[i]] = [link_names[(i + 1) % 4]]
        
        # add the previous loops info to current bennett
        if self.prev_major_name is not None:
            self.link_parents[link_names[1]].append(self.prev_minor_name)
        if self.prev_minor_name is not None:
            self.link_parents[link_names[0]].append(self.prev_major_name)
        self.prev_major_name = link_names[1]
        self.prev_minor_name = link_names[2]

        # --- Render joint visuals
        params = tg.joint_params(self.motor)
        # Use our name-keyed T_world so treemesh_gen can find parent/child frames
        joint_meshes, endpoints = tg.render_revolute_joint_meshes(
            joints, T_world, params, flip_index=flip_arr, flip_axis=flip_axis,
            skip_ids=skip_ids, verbose=self.verbose
        )

        # Render links with our endpoints so bars run (3→0)=a, (0→1)=b, (1→2)=c, (2→3)=d
        link_meshes, _ = tg.render_link_visuals(
            {}, T_world, add_joint=True, joints=joints, joint_endpoints=endpoints, params=params
        )

        meshes = joint_meshes + link_meshes
        return meshes, link_meshes, link_names

    def make_terminal_bar(self, length, q, is_flip=False, terminal_name=None):
        params = tg.joint_params(self.motor)
        axis = np.array([0, 0, 1])

        p3 = np.zeros(3) + length * np.array([-1, 0, 0])

        bar = tg.make_link_box(np.zeros(3), p3, params['thickness'])
        T_bar = np.eye(4)
        T_bar[:3, :3] = rot_about_axis(axis, q)
        bar.apply_transform(T_bar)
        
        self.link_parents[terminal_name] = [self.prev_minor_name]
        return bar
    
    def save_meshes(self, meshes, out_path):
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        trimesh.util.concatenate(meshes).export(str(out))
        print(f"Wrote {out}")

    def generate_bennett(self, axis2, b, m, q, R0, max_rand=50):
        u0 = np.array([0, 0, 1])
        u1 = unit(axis2)

        a = b * np.abs(m)
        p0 = np.zeros(3)

        Rz = rot_about_axis(u0, -q)
        p1 = R0 @ np.array([-b, 0, 0])

        u1_w = unit(R0[:, 2])
        n01 = unit(np.cross(u0, u1_w))
        p3 = Rz @ np.array([-a, 0, 0])
        if self.verbose:
            print(f"u1_w: {u1_w}, n01: {n01}, sin tau: {np.linalg.norm(np.cross(u0, u1_w))}")
            print(f"p1: {p1}, p3: {p3}, angle between p1 and p3: {angle_between(p1, p3)}")
        u1 = u1_w

        xs = self.init_bennett_rand(b, m, p0, u0, p1, u1, p3, q, rand_num=max_rand)
        best_cost = 1e10
        candidates_x = []
        for i in range(xs.shape[0]):
            x0 = xs[i, :]
            # x0 = np.concatenate([p2, u2, u3])
            res = least_squares(
                lambda xx: self.bennett_residual_fix(xx, p0, u0, p1, u1, p3, b_given=b, c_given=a),
                # x0, method='trf', loss='soft_l1',
                x0, method='lm', loss='linear',
                max_nfev=10000, xtol=1e-10, ftol=1e-10, gtol=1e-10, verbose=0
                # max_nfev=10000, xtol=1e-15, ftol=1e-15, gtol=1e-15, verbose=0
            )
            if res.cost < (best_cost + 1e-3):
                best_cost = res.cost
                candidates_x.append(res.x)
                p2 = res.x[0:3]
                u2 = unit(res.x[3:6])
                u3 = unit(res.x[6:9])
                d = np.linalg.norm(p2 - p0)
        # pick the one on the opposite side
        distance = 0
        best_x = None
        for x in candidates_x:
            p2 = x[0:3]
            u2 = unit(x[3:6])
            u3 = unit(x[6:9])
            d = np.linalg.norm(p2 - p0)
            if d > distance:
                distance = d
                best_x = x

        p2 = best_x[0:3]
        u2 = unit(best_x[3:6])
        u3 = unit(best_x[6:9])
        d = np.linalg.norm(p2 - p0)
        d01 = line_distance(p0,u0,p1,u1)
        d21 = line_distance(p1,u1,p2,u2)
        d23 = line_distance(p2,u2,p3,u3)
        d30 = line_distance(p3,u3,p0,u0)
        is_valid = True
        tol = 5e-3
        if not np.isclose(d01, b, atol=tol): is_valid = False
        if not np.isclose(d21, a, atol=tol): is_valid = False
        if not np.isclose(d23, b, atol=tol): is_valid = False
        if not np.isclose(d30, a, atol=tol): is_valid = False
        if self.verbose:
            print(f"p2: {p2}, u2: {u2}, u3: {u3}, d: {d}")
            print(f"d01={d01} (want {b}), d21={d21} (want {a}), d23={d23} (want {b}), d30={d30} (want {a})")
            assert np.isclose(d01, b, atol=tol), f"d01={d01} but want {b}"
            assert np.isclose(d21, a, atol=tol), f"d21={d21} but want {a}"
            assert np.isclose(d23, b, atol=tol), f"d23={d23} but want {b}"
            assert np.isclose(d30, a, atol=tol), f"d30={d30} but want {a}"

        frames = self.joint_frames_from_axes((p0,u0), (p1,u1), (p2,u2), (p3,u3), R_init=R0)
        next_T = frames[1].copy()
        return frames, next_T, (p0, p1, p2, p3), is_valid

    def generate_nonmimic(self, prev_T, joint_angles, flip_index, flip_axis):
        meshes = []
        seg_ends = []
        origin_box = trimesh.creation.box([0.006, 0.006, 0.006])
        origin_box.apply_transform(T_from_xyz_rpy([0, 0, 0.001], [0, 0, 0]))
        meshes.append(origin_box)

        joints = []
        T_world = {'wrist': prev_T}

        # pre-link first
        this_T = np.eye(4)
        this_T[:3, :3] = R.from_quat(self.joint_quaternions[0, :]).as_matrix()
        prev_T = prev_T @ this_T
        T_world["pre_root"] = this_T
        seg_ends.append(prev_T[:3, 3].tolist())
        joints.append({
            'name':   f'joint_fixed_pre_root',
            'parent': 'wrist',
            'child':  'pre_root',
            'type':   'fixed',
            'xyz':    np.zeros(3),           
            'rpy':   R.from_quat(self.joint_quaternions[0, :]).as_euler('xyz', degrees=False),
            'axis':   np.array([0.0, 0.0, 1.0]),  
        })
        self.link_parents["pre_root"] = ["wrist"]

        # first do the non-mimic joints, hard coded for now
        this_T = np.eye(4)
        this_T[:3, 3] = self.pre_link_lengths[0] * np.array([-1, 0, 0])
        prev_T = prev_T @ this_T

        t = joint_angles[0]
        this_T = np.eye(4)
        R_axis = R.from_rotvec(np.array([0, 0, t])).as_matrix()
        this_T[:3, :3] = R_axis
        prev_T = prev_T @ this_T

        T_world["link_0"] = prev_T
        seg_ends.append(prev_T[:3, 3].tolist())
        self.link_parents["link_0"] = ["pre_root"]

        joints.append({
            'name':   f'joint_0',
            'parent': 'pre_root',
            'child':  'link_0',
            'type':   'revolute',
            'xyz':    self.pre_link_lengths[0] * np.array([-1, 0, 0]),           # <<< identity in parent link frame
            'rpy':    np.zeros(3),           # <<< identity in parent link frame
            'axis':   np.array([0.0, 0.0, 1.0]),  # z is hinge axis in joint-local frame
        })
        joints.append({
            'name':   f'joint_fixed_pre_branch1',
            'parent': 'link_0',
            'child':  'pre_branch1',
            'type':   'fixed',
            'xyz':    self.link_lengths[0] * np.array([-1, 0, 0]),           
            'rpy':   R.from_quat(self.joint_quaternions[1, :]).as_euler('xyz', degrees=False),
            'axis':   np.array([0.0, 0.0, 1.0]),  
        })

        params = tg.joint_params(self.motor)
        t = params['thickness']
        visuals = {
            'link_0': [
                {'type':'box', 'size':[float(self.link_lengths[0]), t, t],
                'xyz':[-0.5*float(self.link_lengths[0]), 0, 0], 'rpy':[0,0,0]}
            ],
        }
        joint_meshes, joint_endpoints = tg.render_revolute_joint_meshes(joints, T_world, params, verbose=self.verbose, flip_index=flip_index, flip_axis=flip_axis)
        meshes.extend(joint_meshes)
        link_meshes, link_names = tg.render_link_visuals(visuals, T_world, add_joint=True, joints=joints, joint_endpoints=joint_endpoints, params=params)
        meshes.extend(link_meshes)

        return meshes, link_meshes, link_names, prev_T, seg_ends

    def generate_pre_link(self, branch_id, prev_T, joint_angles, first_flip_arr, first_flip_axis):
        T_world = {}
        meshes = []
        seg_ends = []
        joints = []
        bid = branch_id
        jid = np.sum(self.joint_list[:branch_id])

        T_world["link_0"] = prev_T
        this_T = np.eye(4)
        this_T[:3, :3] = R.from_quat(self.joint_quaternions[jid, :]).as_matrix()
        this_T[:3, 3] = self.link_lengths[0] * np.array([-1, 0, 0])
        prev_T = prev_T @ this_T
        T_world[f"pre_branch{bid}"] = prev_T
        seg_ends.append(prev_T[:3, 3].tolist())
        joints.append({
            'name':   f'joint_fixed_pre_branch{bid}',
            'parent': 'link_0',
            'child':  f'pre_branch{bid}',
            'type':   'fixed',
            'xyz':    self.link_lengths[0] * np.array([-1, 0, 0]),           
            'rpy':   R.from_quat(self.joint_quaternions[jid, :]).as_euler('xyz', degrees=False),
            'axis':   np.array([0.0, 0.0, 1.0]),  
        })
        joints.append({
            'name':   f'joint_b{bid}_1',
            'parent': f'pre_branch{bid}',
            'child':  f'link_b{bid}_1',
            'type':   'revolute',
            'xyz':    self.pre_link_lengths[bid] * np.array([-1, 0, 0]),           
            'rpy':   np.zeros(3),
            'axis':   np.array([0.0, 0.0, 1.0]),  
        })
        self.link_parents[f"pre_branch{bid}"] = ["link_0"]
        self.link_parents[f"link_b{bid}_1"] = [f"pre_branch{bid}"]

        params = tg.joint_params(self.motor)
        t = params['thickness']
        visuals = {
            f'pre_branch{bid}': [
                {'type':'box', 'size':[float(self.pre_link_lengths[bid]), t, t],
                'xyz':[-0.5*float(self.pre_link_lengths[bid]), 0, 0], 'rpy':[0,0,0]}
            ],
        }

        # add the pre-link transform to the next bennett
        T_next = np.eye(4)
        T_next[:3, 3] = float(self.pre_link_lengths[bid]) * np.array([-1, 0, 0])
        prev_T = prev_T @ T_next

        t = joint_angles[jid]
        this_T = np.eye(4)
        R_axis = R.from_rotvec(np.array([0, 0, t])).as_matrix()
        this_T[:3, :3] = R_axis
        prev_T = prev_T @ this_T
        
        flip_index = np.zeros(len(joints), dtype=bool)
        flip_index[0] = first_flip_arr[0]
        flip_axis = np.zeros(len(joints), dtype=bool)
        flip_axis[0] = first_flip_axis[0]
        skip_ids = [len(joints) - 1]
        joint_meshes, joint_endpoints = tg.render_revolute_joint_meshes(joints, T_world, params, flip_index=flip_index, flip_axis=flip_axis, skip_ids=skip_ids, verbose=self.verbose)
        meshes.extend(joint_meshes)
        link_meshes, link_names = tg.render_link_visuals(visuals, T_world, add_joint=True, joints=joints, joint_endpoints=joint_endpoints, params=params)
        meshes.extend(link_meshes)
        self.prev_major_name = f'pre_branch{bid}'

        return meshes, link_meshes, link_names, prev_T, seg_ends

    def get_best_idx(self, joint_angles):
        min_angle = 0.1
        mimic_ids = [1, 2]
        abs_angles = np.abs(joint_angles[:, mimic_ids])
        angle_arr = (abs_angles > min_angle).astype(int)
        idxs = np.where(np.sum(angle_arr, axis=1) == len(mimic_ids))
        assert len(idxs) == 1, f"Expected 1 index, got {len(idxs)}"
        idxs = idxs[0]
        assert len(idxs) > 0, f"Expected at least 1 index, got {len(idxs)}"
        random_idx = np.random.randint(0, len(idxs))
        if self.verbose:
            print(f"length {len(idxs)} angle idx {idxs[random_idx]}: {joint_angles[idxs[random_idx], :]}")
        return idxs[random_idx]

    def generate_finger(self, init_q=0.0, add_end_bar=True, use_idx=0, max_rand=10, angle_diff=False, default_flip=True):
        J = self.J
        assert J > 1, "At least 2 joints are required"
        meshes = []
        prev_T = np.eye(4)
        seg_ends = []

        flip_arrs = np.array([[[0,0,0,0], 
                            [0, 1, 0, 0], 
                            [1, 0, 0, 0],
                            [0, 0, 0, 0]],
                            [[0, 0, 0, 0],
                            [0, 0, 0, 0],
                            [0, 0, 0, 0],
                            [0, 0, 0, 0]]], dtype=bool)
        flip_axes = np.array([[[0,0,0,0], 
                            [0, 0, 1, 0], 
                            [0, 0, 0, 0],
                            [0, 0, 0, 0]],
                            [[0, 0, 0, 0],
                            [0, 0, 0, 0],
                            [0, 0, 0, 0],
                            [0, 0, 0, 0]]], dtype=bool)
        if default_flip:
            if self.verbose:
                print(f"Using default flip...")
            flip_arrs = np.zeros((2, 4, 4), dtype=bool)
            flip_axes = np.zeros((2, 4, 4), dtype=bool)
        
        for i in range(flip_arrs.shape[0]):
            assert flip_arrs[i, 1, 1] == flip_arrs[i, 2, 0], f"flip_arrs[1, 1] = flip_arrs[2, 0]"
            assert flip_axes[i, 1, 1] == flip_axes[i, 2, 0], f"flip_axes[1, 1] = flip_axes[2, 0]"
            assert flip_arrs[i, 2, 1] == flip_arrs[i, 3, 0], f"flip_arrs[2, 1] = flip_arrs[3, 0]"
            assert flip_axes[i, 2, 1] == flip_axes[i, 3, 0], f"flip_axes[2, 1] = flip_axes[3, 0]"
        mimic_offset = np.hstack([np.zeros([1]), self.mimic_offset])

        best_idx = 0
        # check if use_ids is a number
        if use_idx.isdigit():
            best_idx = int(use_idx)
        elif use_idx == 'random':
            best_idx = np.random.randint(0, self.joint_angles.shape[0])
        else:
            raise ValueError(f"Invalid use_idx: {use_idx}")

        joint_angles = self.joint_angles[best_idx, :]
        if self.verbose:
            print(f"joint_angles: {joint_angles}")
        meshes, link_meshes, link_names, prev_T, seg_ends_nonmimic = self.generate_nonmimic(prev_T, joint_angles, flip_index=flip_arrs[0, 0:1, 0], flip_axis=flip_axes[0, 0:1, 0])
        self.collision_check.add_meshes(link_meshes, link_names, self.link_parents)
        seg_ends.extend(seg_ends_nonmimic)

        base_T = prev_T.copy()

        total_links = 1
        j = self.joint_list[0]
        branch_id = 1
        non_valid_count = 0
        angle_diff_list = []

        while branch_id < len(self.joint_list) and (j < J):
            branch_j = j - (branch_id - 1)*self.joint_list[branch_id-1]
            if self.verbose:
                print(f"joint_list: {self.joint_list}, branch_id: {branch_id}, j: {j}, branch_j: {branch_j}")

            mesh, link_meshes, link_names, prev_T, seg_ends_pre = self.generate_pre_link(branch_id, base_T, joint_angles, flip_arrs[branch_id-1, 1:2, 0], flip_axes[branch_id-1, 1:2, 0]) 
            self.collision_check.add_meshes(link_meshes, link_names, self.link_parents)
            meshes.extend(mesh)
            seg_ends.extend(seg_ends_pre)
            seg_ends.append(prev_T[:3, 3].tolist())

            prev_p1 = None
            prev_p2 = None
            while (branch_j < self.joint_list[branch_id]) and (j < J-1):
                init_q = joint_angles[j] + self.mimic_nonmajor_offset[j-1]
                if self.verbose:
                    print(f"branch_id: {branch_id}, j: {j}, init_q: {init_q}, joint_angles[j]: {joint_angles[j]}, mimic_nonmajor_offset[j-1]: {self.mimic_nonmajor_offset[j-1]}")
                    print(f"Building R_init for joint {j} and {j+1}")
                    print(f"Joint quaternions: {self.joint_quaternions[j+1, :]}")
                    print(f"Mimic offset: {self.mimic_offset[j-1]}")
                    print(f"Mimic k: {self.mimic_k[j]}")
                    print(f"Init q: {init_q}")
                    print(f"Joint angle: {joint_angles[j]}")

                this_R0 = R.from_quat(self.joint_quaternions[j+1, :]).as_matrix()
                try:
                    frames, next_T, ps, is_valid = self.generate_bennett(this_R0[:, 2], self.link_lengths[j], self.mimic_k[j], init_q, this_R0, max_rand=max_rand)
                    if not is_valid:
                        non_valid_count += 5
                except Exception as e:
                    print(f"Error generating Bennett: {e}")
                    raise e

                # test
                if angle_diff:
                    ps = np.array(ps)
                    ps = np.hstack([ps, np.ones([ps.shape[0], 1])])
                    ps = prev_T @ ps.T
                    ps = ps.T[:, :3]
                    p0, p1, p2, p3 = ps
                    if prev_p1 is not None and prev_p2 is not None:
                        parent_bar = prev_p2 - prev_p1
                        child_bar = p3 - p0
                        if self.verbose:
                            print(f"prev_p1: {prev_p1}, prev_p2: {prev_p2}, p0: {p0}, p1: {p1}, p2: {p2}, p3: {p3}")
                            angle = np.arccos(np.dot(parent_bar, child_bar) / (np.linalg.norm(parent_bar) * np.linalg.norm(child_bar)))
                            print(f"angle: {angle}, joint_angles[j]: {joint_angles[j]}")
                            # angle_diff_list.append(angle * self.link_lengths[j])
                    if self.verbose:
                        l0 = p3 - p0
                        l1 = p1 - p0
                        this_p_angle = np.arccos(np.dot(l1, l0) / (np.linalg.norm(l0) * np.linalg.norm(l1)))
                        print(f"this_p_angle: {this_p_angle}, joint_angles[j]: {joint_angles[j]}")
                    prev_p1 = p1
                    prev_p2 = p2

                Rz = R.from_rotvec(np.array([0, 0, joint_angles[j+1]])).as_matrix()
                next_T[:3, :3] = next_T[:3, :3] @ Rz

                skip_ids = [] if branch_j == 1 else [0]
                mesh, link_meshes, link_names = self.bennett_to_stl(frames,  
                                        flip_arr=flip_arrs[branch_id-1, branch_j, :], 
                                        flip_axis=flip_axes[branch_id-1, branch_j, :],
                                        skip_ids=skip_ids,
                                        link_id0=total_links,
                                        branch_id=branch_id)
                total_links += len(link_meshes)
                for idx, m in enumerate(mesh):
                    m.apply_transform(prev_T)
                self.collision_check.add_meshes(link_meshes, link_names, self.link_parents)

                meshes.extend(mesh)
                prev_T = prev_T @ next_T
                seg_ends.append(prev_T[:3, 3].tolist())

                j += 1
                branch_j += 1

                in_m = mesh[-3]
                m_line = np.array(in_m.vertices[2]) - np.array(in_m.vertices[0])
            if self.verbose:
                print(f"prev_major_name: {self.prev_major_name}, prev_minor_name: {self.prev_minor_name}")

            # the last link is just a bar
            if add_end_bar and j < J:
                terminal_name = f'ee_bar{branch_id}'
                bar = self.make_terminal_bar(self.link_lengths[j], 0, is_flip=flip_arrs[branch_id-1, -1, 1], terminal_name=terminal_name)
                bar.apply_transform(prev_T)
                meshes.append(bar)

                length = float(self.link_lengths[j])
                p_tip_local = np.array([-length, 0.0, 0.0], dtype=np.float32)

                # ktree-style tip on the kinematic centerline:
                tip_world = prev_T[:3, :3] @ p_tip_local + prev_T[:3, 3]

                # use this for seg_ends comparison
                seg_ends.append(tip_world.tolist())
                self.collision_check.add_meshes([bar], [terminal_name], self.link_parents)

                # test angle
                if angle_diff:
                    if prev_p1 is not None and prev_p2 is not None:
                        bar_line = tip_world - prev_p1
                        m_line = prev_p2 - prev_p1
                        angle = np.arccos(np.dot(m_line, bar_line) / (np.linalg.norm(m_line) * np.linalg.norm(bar_line)))
                        angle_diff_list.append(angle * self.link_lengths[j])
                        if self.verbose:
                            print(f"********ee bar {branch_id} angle: {angle}")
                j += 1

            branch_id += 1

        if self.verbose:
            print(f"best_idx: {best_idx}, seg_ends: {seg_ends}")
            print(f"non_valid_count: {non_valid_count}")
        self.non_valid_count = non_valid_count
        self.angle_diff_list = angle_diff_list
        return meshes, best_idx
    
    def reset(self):
        self.collision_check = CollisionCheck(verbose=self.verbose)
        self.link_parents = {}
        self.non_valid_count = 0
        self.angle_diff_list = []
        self.prev_major_name = None
        self.prev_minor_name = None
    
    def get_total_collisions(self):
        return self.collision_check.total_collisions() + self.non_valid_count

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, required=True)
    ap.add_argument("--output", type=str, default="finger.stl")
    ap.add_argument("--max_J", type=int, default=4)
    ap.add_argument("--init_q", type=float, default=0)
    ap.add_argument("--end_bar", type=str, default="True")
    ap.add_argument("--use_idx", type=str, default="0")
    ap.add_argument("--test_fk", action="store_true", default=False)
    ap.add_argument("--max_rand", type=int, default=10)
    ap.add_argument("--verbose", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--default_flip", action="store_true", default=False)
    ap.add_argument("--motor", type=str, default=None,
                    help="Override the actuator profile recorded in the design file.")
    args = ap.parse_args()
    add_end_bar = args.end_bar.lower() == "true"

    np.random.seed(args.seed)

    curr_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(curr_dir, args.input)
    finger_gen = FingerGen(verbose=args.verbose, motor=args.motor)
    finger_gen.load_design(input_file, max_J=args.max_J)
    start_time = time.time()
    meshes, best_idx = finger_gen.generate_finger(init_q=args.init_q, add_end_bar=add_end_bar, use_idx=args.use_idx, max_rand=args.max_rand, angle_diff=True, default_flip=args.default_flip)
    end_time = time.time()
    print(f"Time taken for generate_finger: {end_time - start_time:.2f} seconds")
    finger_gen.save_meshes(meshes, args.output)

    print(f"total collisions: {finger_gen.get_total_collisions()}")

    np.set_printoptions(precision=8, suppress=True)

    # test FK
    if args.test_fk:
        learner = KinematicsTreeLearner(finger_gen.joint_list, device='cuda', freeze_design=True, is_mimic=True, mimic_arr=finger_gen.mimic_arr)
        joint_angles = load_design(learner, args.input, is_mimic=True)
        print(f"best_idx: {best_idx}, joint_angles: {joint_angles[best_idx, :]}")
        pred, eff_angles, seg_ends, ranges, axes_list = learner.forward_mimic_with_segments(joint_angles)
        print(f"eff_angles: {eff_angles[best_idx, :].cpu().numpy()}")
        b1_end = ranges["b1"][1]
        print(f"seg_ends b1: {seg_ends[best_idx, :b1_end, 0, :].cpu().numpy()}")
        start = seg_ends[best_idx, b1_end - 1, 0, :].cpu().numpy()
        tip = seg_ends[best_idx, b1_end - 1, 1, :].cpu().numpy()
        print("b1_end: ", b1_end, "tip: ", tip, "length: ", norm(tip - start))

        if args.max_J > finger_gen.joint_list[0:2].sum():
            b2_start, b2_end = ranges["b2"]
            print(f"seg_ends b2: {seg_ends[best_idx, b2_start:b2_end, 0, :].cpu().numpy()}")
            start = seg_ends[best_idx, b2_end-1, 0, :].cpu().numpy()
            tip = seg_ends[best_idx, b2_end-1, 1, :].cpu().numpy()
            print("b2 start: ", b2_start, "b2 end: ", b2_end, "tip: ", tip, "length: ", norm(tip - start))
