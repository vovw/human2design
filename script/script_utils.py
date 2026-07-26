import os
import torch
import torch.nn.functional as F
import numpy as np
from scipy.spatial.transform import Rotation as R

def gram_schmidt_6d(x):
    batch = x.shape[0]
    x = x.view(batch, 2, 3)     # (B,2,3) not (B,3,2)
    a1 = x[:, 0, :]             # col0 xyz
    a2 = x[:, 1, :]             # col1 xyz

    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)

    return torch.stack([b1, b2, b3], dim=-1) 

def rotation_6d_to_matrix(x):
    """Convert 6D rotation representation to 3x3 rotation matrix"""
    return gram_schmidt_6d(x)

def rot_to_6d(R):          # pack first two columns
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)

def segment_pairwise_dist(
    seg_ends,             # (B, L, 2, 3): [start,end] points per link
    mask_keep=None,       # (B, L, L) bool; True=keep, False=ignore
    mask_value=1e3,
    eps=1e-9
):
    """
    Returns:
      d_seg:   (B, L, L) Euclidean distance between closest points on segments
    """
    B, L, _, _ = seg_ends.shape
    p0 = seg_ends[:, :, 0, :]                  # (B,L,3)
    p1 = seg_ends[:, :, 1, :]
    r  = p1 - p0                                # (B,L,3)
    a  = (r * r).sum(-1).clamp_min(eps)         # (B,L)

    # pairwise broadcast
    p0_i = p0[:, :, None, :]                    # (B,L,1,3)
    r_i  = r[:, :, None, :]                     # (B,L,1,3)
    a_i  = a[:, :, None]                        # (B,L,1)

    q0_j = p0[:, None, :, :]                    # (B,1,L,3)
    s_j  = r[:, None, :, :]                     # (B,1,L,3)
    e_j  = a[:, None, :]                        # (B,1,L)

    w0    = p0_i - q0_j                         # (B,L,L,3)
    b_ij  = (r_i * s_j).sum(-1)                 # (B,L,L)
    c_i   = (r_i * w0).sum(-1)                  # (B,L,L)
    d_j   = (s_j * w0).sum(-1)                  # (B,L,L)

    denom = (a_i * e_j - b_ij * b_ij).clamp_min(eps)
    sc = (b_ij * d_j - c_i * e_j) / denom       # unconstrained
    tc = (a_i * d_j - b_ij * c_i) / denom

    # clamp to segments
    sc = sc.clamp(0.0, 1.0)
    tc = tc.clamp(0.0, 1.0)

    # closest points on each segment
    cp = p0_i + sc.unsqueeze(-1) * r_i          # (B,L,L,3)
    cq = q0_j + tc.unsqueeze(-1) * s_j          # (B,L,L,3)
    d_vec = cp - cq
    d_seg = d_vec.norm(dim=-1)                  # (B,L,L)

    # build mask: drop self-pairs by default
    eye = torch.eye(L, device=seg_ends.device, dtype=torch.bool).unsqueeze(0)
    keep = ~eye
    if mask_keep is not None:
        keep = keep & mask_keep

    # set masked entries to mask_value
    d_seg = d_seg * keep + mask_value * (~keep)
    return d_seg

def append_fname(fname, seed=None, tree_struct=None, mimic_arr=None, total_loss=None, num_converged=None, suffix=None):
    if seed is not None: fname += f"_seed{seed}"
    if tree_struct: fname += f"_tree{tree_struct}"
    if mimic_arr is not None: fname += f"_mimic{mimic_arr}"
    if total_loss is not None: fname += f"_loss{total_loss:.4f}"
    if num_converged is not None: fname += f"_conv{num_converged}"
    if suffix is not None: fname += f"_{suffix}"
    return fname

def resolve_data_path(name_or_path):
    """Resolve a path under the repo ``data/`` directory.

    Bare names (e.g. ``oakink_contact_tip``) map to ``<repo>/data/<name>``.
    Absolute paths, or relative paths that contain a separator / start with ``.``,
    are returned as absolute paths (relative to the current working directory).
    """
    if os.path.isabs(name_or_path):
        return name_or_path
    if os.sep in name_or_path or name_or_path.startswith("."):
        return os.path.abspath(name_or_path)
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(curr_dir, "..", "data", name_or_path))

def load_contact_data(seq_name, start_frame, end_frame, max_traj=-1, side="rh", frame_skip=-1, random_traj=False, data_dir="oakink_contact_tip", contact_file_path=None, want_orient=False, print_info=False):
    data_path = resolve_data_path(data_dir)
    contact_files = []
    tip6d_list = []
    contact_points = None
    traj_indices = []
    num_traj = 0
    file_names = []
    tip_rots = None

    if seq_name == "all":
        # load all contact files in the directory
        contact_files = [f for f in os.listdir(data_path) if f.endswith(".npz")]
        
        if random_traj:
            assert max_traj > 0, "max_traj must be greater than 0 when random_traj is True"
            # load random contact files in the directory
            contact_files = np.random.choice(contact_files, max_traj, replace=False)
            if print_info: print(f"Loaded {len(contact_files)} random contact files")

        contact_points = []
        tip_rots = []
        start_idx = 0

        for contact_file in contact_files:
            file_names.append(contact_file.split('.')[0])
            if side not in contact_file: continue
            contact_data = np.load(os.path.join(data_path, contact_file), allow_pickle=True)
            this_contact_points = contact_data['contact_points'][start_frame:end_frame]
            if end_frame < 0: end_frame = this_contact_points.shape[0]
            if frame_skip > 1:
                this_contact_points = this_contact_points[::frame_skip]
            contact_points.append(this_contact_points)

            if want_orient:
                if "tip_rot" not in contact_data.files and print_info:
                    print(f"[load_contact_data] Missing tip_rot in {contact_file}. "
                          f"Falling back to position-only return.")
                    want_orient = False
                    tip6d_list = []
                else:
                    tip_data = contact_data["tip_rot"][start_frame:end_frame]
                    this_tip6d = tip_data[:, :2, :, :2]
                    if frame_skip > 1:
                        this_tip6d = this_tip6d[::frame_skip]
                    tip6d_list.append(this_tip6d)

            end_idx = start_idx + contact_points[-1].shape[0]
            traj_indices.append([start_idx, end_idx])
            start_idx = end_idx
            num_traj += 1
            if max_traj > 0 and num_traj >= max_traj:
                break

        contact_points = np.concatenate(contact_points, axis=0)
        contact_points = contact_points[:, :2, :]
        if print_info: print(f"Contact points shape: {contact_points.shape}")
        if want_orient and len(tip6d_list) > 0:
            tip6d_all = np.concatenate(tip6d_list, axis=0)
            if print_info: print(f"Tip 6D shape: {tip6d_all.shape}")

    else:
        file_names.append(seq_name)
        contact_file = os.path.join(data_path, f"{seq_name}.npz")
        if contact_file_path is not None:
            contact_file = contact_file_path
        contact_data = np.load(contact_file, allow_pickle=True)
        contact_points = contact_data['contact_points'][start_frame:end_frame]
        if end_frame < 0: end_frame = contact_points.shape[0]
        contact_points = contact_points[:, :2, :]
        if frame_skip > 1:
            contact_points = contact_points[::frame_skip, :, :]
        if print_info: print(f"Contact points shape: {contact_points.shape}")
        traj_indices = [[start_frame, end_frame]]

        if "tip_rot" not in contact_data.files:
            if print_info: print(f"[load_contact_data] Missing tip_rot in {os.path.basename(contact_file)}. "
                  f"Returning position-only.")
            tip_rots = None
        else:
            tip_data = contact_data["tip_rot"][start_frame:end_frame]
            tip6d_all = tip_data[:, :2, :, :2]
            if frame_skip > 1:
                tip6d_all = tip6d_all[::frame_skip, :, :]
            if print_info: print(f"Tip 6D shape: {tip6d_all.shape}")
    traj_indices = np.array(traj_indices)
    if print_info: print(f"Traj indices: {traj_indices}")

    if want_orient:
        return contact_points, tip6d_all, traj_indices, file_names
    return contact_points, traj_indices, file_names

def Rz_T(theta):
    cos_theta, sin_theta = torch.cos(theta), torch.sin(theta)
    return torch.stack([
        torch.stack([cos_theta, sin_theta, torch.zeros_like(theta)], dim=1),
        torch.stack([-sin_theta, cos_theta, torch.zeros_like(theta)], dim=1),
        torch.stack([torch.zeros_like(theta), torch.zeros_like(theta), torch.ones_like(theta)], dim=1)
    ], dim=2)

def get_sin_tau_parent(axes: torch.Tensor, skip_first: bool = False) -> torch.Tensor:
    if axes.shape[-1] != 3:
        raise ValueError(f"axes must have last dim 3, got {axes.shape}")

    u = F.normalize(axes, dim=-1, eps=1e-9)

    # If you want old behavior: skip the first joint axis (only meaningful for (N,3) style)
    if skip_first and u.ndim >= 2 and u.shape[0] >= 2:
        u = u[1:]

    # z-hat
    z = torch.tensor([0.0, 0.0, 1.0], device=u.device, dtype=u.dtype)
    # broadcast z to u's shape
    z = z.view(*([1] * (u.ndim - 1)), 3).expand_as(u)

    # sin(tau) = || z × u || since both are unit vectors
    return torch.linalg.vector_norm(torch.cross(z, u, dim=-1), dim=-1)

def load_design(learner, design_file, is_mimic=False):
    """
    Load design (geometry + orientations + mimic params) saved by save_joint_angles
    and map it into the current parameterization.

    Expects files created by this script, i.e. containing:
        - joint_list
        - link_lengths
        - pre_link_lengths
        - joint_quaternions
        - axis_params (or bennett_axis)
        - mimic_arr (optional)
        - mimic_offset (optional)
        - mimic_k (optional; = mimic_k_res + sin_tau_parent)
    """
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    design_path = os.path.join(curr_dir, "..", "output", design_file)
    if not os.path.exists(design_path):
        design_path = os.path.join(curr_dir, design_file)
    print(f"Loading design from: {design_path}")
    design_data = np.load(design_path, allow_pickle=True)

    # ==== 1) Joint structure consistency ====
    if 'joint_list' in design_data:
        loaded_joint_list = np.array(design_data['joint_list'], dtype=int)
        if loaded_joint_list.sum() != learner.joint_list.sum():
            raise ValueError(
                f"[load_design] joint_list mismatch: file sum={loaded_joint_list.sum()}, "
                f"model sum={learner.joint_list.sum()}."
            )

    total_joints = int(learner.joint_list.sum())
    J = learner.mimic_arr.numel()  # = total_joints - 1

    # ==== 2) Link lengths ====
    if 'link_lengths' in design_data:
        ll = np.array(design_data['link_lengths'], dtype=np.float32).reshape(-1)
        if ll.shape[0] != total_joints:
            raise ValueError(
                f"[load_design] link_lengths size mismatch: file={ll.shape[0]}, expected={total_joints}"
            )
        learner.link_lengths.data = torch.from_numpy(ll).to(learner.device)

    if 'pre_link_lengths' in design_data:
        pll = np.array(design_data['pre_link_lengths'], dtype=np.float32).reshape(-1)
        if pll.shape[0] != learner.pre_link_lengths.shape[0]:
            raise ValueError(
                f"[load_design] pre_link_lengths size mismatch: file={pll.shape[0]}, "
                f"expected={learner.pre_link_lengths.shape[0]}"
            )
        learner.pre_link_lengths.data = torch.from_numpy(pll).to(learner.device)

    # ==== 3) Joint orientations (from quaternions -> 6D) ====
    if 'joint_quaternions' in design_data:
        joint_quats = np.array(design_data['joint_quaternions'])
        if joint_quats.shape[0] != total_joints:
            raise ValueError(
                f"[load_design] joint_quaternions size mismatch: file={joint_quats.shape[0]}, "
                f"expected={total_joints}"
            )
        R_mats = R.from_quat(joint_quats).as_matrix()          # (J,3,3)
        # joint_6d = R_mats[:, :, :2].reshape(total_joints, 6)   # first two columns
        # learner.joint_orientations.data = torch.from_numpy(
        #     joint_6d.astype(np.float32)
        # ).to(learner.device)
        joint_6d = np.concatenate([R_mats[:, :, 0], R_mats[:, :, 1]], axis=1)  # (J,6)
        learner.joint_orientations.data = torch.from_numpy(joint_6d.astype(np.float32)).to(learner.device)

    # ==== 4) Axis / Bennett geometry (fill joint_projected_R z-columns etc.) ====
    axes_np = None
    if is_mimic:
        if 'axis_params' in design_data and design_data['axis_params'] is not None:
            axes_np = np.array(design_data['axis_params'], dtype=np.float32)
        elif 'bennett_axis' in design_data and design_data['bennett_axis'] is not None:
            axes_np = np.array(design_data['bennett_axis'], dtype=np.float32)

        axes_t = None
        if axes_np is not None:
            # Expect shape (total_joints, 3)
            if axes_np.ndim == 2 and axes_np.shape[1] == 3:
                if axes_np.shape[0] != total_joints:
                    print(
                        f"[load_design] Warning: axis_params length {axes_np.shape[0]} "
                        f"!= total_joints {total_joints}; truncating/clamping."
                    )
                n = min(axes_np.shape[0], total_joints)
                axes_t = torch.from_numpy(axes_np[:n]).to(learner.device)
                # Update child z-axes record (only z column touched; x,y left as-is)
                learner.joint_projected_R[:n, :, 2] = axes_t
            else:
                print("[load_design] Warning: axis_params/bennett_axis has unexpected shape; ignored.")

        # ==== 5) Mimic configuration (mimic_arr, offsets, residual k) ====
        # mimic_arr
        loaded_mimic_arr = design_data.get('mimic_arr', None)
        if loaded_mimic_arr is not None and loaded_mimic_arr is not None:
            ma = np.array(loaded_mimic_arr).astype(bool).reshape(-1)
            if ma.size == J:
                learner.mimic_arr = torch.from_numpy(ma).to(learner.device)
                learner.non_mimic_arr = torch.tensor(
                    np.hstack([np.ones(1, dtype=bool), ~ma]),
                    device=learner.device,
                    dtype=torch.bool,
                )
                learner.is_mimic = bool(ma.any())
            else:
                print(
                    f"[load_design] Warning: mimic_arr size {ma.size} != expected {J}; "
                    "keeping existing mimic_arr."
                )

        # mimic_offset
        loaded_mo = design_data.get('mimic_offset', None)
        if loaded_mo is not None and loaded_mo is not None:
            mo = np.array(loaded_mo, dtype=np.float32).reshape(learner.mimic_offset.shape)
            learner.mimic_offset.data = torch.from_numpy(mo).to(learner.device)

        loaded_mimic_nonmajor_offset = design_data.get('mimic_nonmajor_offset', None)
        if loaded_mimic_nonmajor_offset is not None and loaded_mimic_nonmajor_offset is not None:
            mimic_nonmajor_offset = np.array(loaded_mimic_nonmajor_offset, dtype=np.float32).reshape(learner.mimic_nonmajor_offset.shape)
            learner.mimic_nonmajor_offset.data = torch.from_numpy(mimic_nonmajor_offset).to(learner.device)

        loaded_mk_res = design_data.get('mimic_k_res', None)
        if loaded_mk_res is not None and loaded_mk_res is not None:
            mk_res = np.array(loaded_mk_res, dtype=np.float32).reshape(1, -1)
            if mk_res.shape[1] != J:
                print(
                    f"[load_design] Warning: mimic_k_res size {mk_res.shape[1]} != expected {J}; "
                    "ignoring mimic_k_res."
                )
            else:
                learner.mimic_k_res.data = torch.from_numpy(mk_res).to(learner.device)
        mimic_k = design_data.get('mimic_k', None)
        if mimic_k is not None and mimic_k is not None:
            mk = np.array(mimic_k, dtype=np.float32).reshape(1, -1)
            if mk.shape[1] != J:
                print(
                    f"[load_design] Warning: mimic_k size {mk.shape[1]} != expected {J}; "
                    "ignoring mimic_k."
                )
            else:
                learner.mimic_k = torch.from_numpy(mk).to(learner.device)

    # load joint angles
    loaded_joint_angles = design_data.get('joint_angles', None)
    if loaded_joint_angles is None: return None

    joint_angles = np.array(loaded_joint_angles, dtype=np.float32)

    print("[load_design] Design successfully loaded and mapped to current model.")
    return torch.from_numpy(joint_angles).to(learner.device)