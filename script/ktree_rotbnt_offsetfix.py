import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import time
import numpy as np
import os

import argparse
from script.script_utils import *
from script.motors import MotorSpec, add_motor_arg, get_motor

# Default actuator profile. The module-level bounds below are kept so that
# existing importers keep working; anything motor-dependent should read the
# corresponding attribute off a KinematicsTreeLearner instead, since that
# reflects the profile the model was actually built with.
DEFAULT_MOTOR_SPEC = get_motor(None)

LINK_WIDTH = DEFAULT_MOTOR_SPEC.link_width
MIN_LINK_LENGTH = DEFAULT_MOTOR_SPEC.min_link_length
MIN_MIMIC_LINK_LENGTH = DEFAULT_MOTOR_SPEC.min_mimic_link_length
MAX_LINK_LENGTH = DEFAULT_MOTOR_SPEC.max_link_length

# Kinematic, not actuator-dependent: keeps joints away from the singular
# fully-extended pose regardless of which servo drives them.
MIN_JOINT_ANGLE = 0.3

def step_perp_to_Z(curr_rot, link_len):
    # curr_rot: (B,3,3), link_len: scalar tensor
    B = curr_rot.shape[0]
    I  = torch.eye(3, device=curr_rot.device).unsqueeze(0).expand(B, 3, 3)
    ez = torch.tensor([0., 0., 1.], device=curr_rot.device).view(1, 3, 1).expand(B, 3, 1)
    exm= torch.tensor([-1., 0., 0.], device=curr_rot.device).view(1, 3, 1).expand(B, 3, 1)

    z_world = F.normalize((curr_rot @ ez).squeeze(-1), dim=-1) # (B,3)
    P = I - z_world.unsqueeze(-1) @ z_world.unsqueeze(1)   # (B,3,3)

    cand = (curr_rot @ exm).squeeze(-1)  # (B,3)
    v = (P @ cand.unsqueeze(-1)).squeeze(-1)    # (B,3)
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)   # (B,3)
    return v * link_len.view(-1, 1)       # (B,3)

def bring_childZ_into_plane_perp_ex(R_joint, ex, eps=1e-9):
    """
    R_joint: (B,3,3)  child->parent rotation (columns in parent frame)
    ex:      (3,) or (B,3) parent X (plane normal) in parent frame

    Returns: (B,3,3) rotation with z ⟂ ex, keeping x close to ex.
    """
    B = R_joint.shape[0]
    if ex.dim() == 1:
        ex = ex.view(1, 3).expand(B, 3)  # make it (B,3)

    x_p = ex                             # (B,3)
    z_c = R_joint[:, :, 2]               # (B,3)

    # z' = proj(z_c onto plane ⟂ x_p)
    z_new = z_c - (z_c * x_p).sum(-1, keepdim=True) * x_p
    z_new = F.normalize(z_new, dim=-1, eps=eps)

    # x' = x_p projected to be ⟂ z'
    x_new = x_p - (x_p * z_new).sum(-1, keepdim=True) * z_new
    x_new = F.normalize(x_new, dim=-1, eps=eps)

    # y' = z' × x'
    y_new = torch.cross(z_new, x_new, dim=-1)

    return torch.stack([x_new, y_new, z_new], dim=-1)  # (B,3,3)

def any_perp(v):
    # pick a stable vector not collinear with v
    e = torch.tensor([1.,0.,0.], device=v.device, dtype=v.dtype)
    use_y = (v[...,0].abs() > 0.9)
    e = torch.where(use_y.unsqueeze(-1), torch.tensor([0.,1.,0.], device=v.device, dtype=v.dtype), e)
    # Gram–Schmidt to get something ⟂ v
    w = e - (v*e).sum(-1, keepdim=True)*v
    return F.normalize(w, dim=-1)

@torch.no_grad()
def init_orientations_away(num_joints, device, angle_min=0.5, dtype=torch.float32):
    ez = torch.tensor([0.,0.,1.], device=device, dtype=dtype)
    cos_max = torch.cos(torch.tensor(angle_min, device=device, dtype=dtype))  # |dot(z,ez)| <= cos_max

    # random unit z
    z = F.normalize(torch.randn(num_joints, 3, device=device, dtype=dtype), dim=-1)

    # fix those too close to either pole (|dot| > cos_max)
    dot = (z * ez).sum(-1).abs()
    bad = dot > cos_max
    if bad.any():
        zb = z[bad]
        p = any_perp(zb)                              # something ⟂ zb
        alpha = torch.tensor(angle_min * 1.5, device=device, dtype=dtype)           # push a bit past margin
        zb_new = F.normalize(torch.cos(alpha)*zb + torch.sin(alpha)*p, dim=-1)
        z = z.clone()
        z[bad] = zb_new

    # make an orthonormal frame (x,y,z), random “clocking” about z
    x0 = any_perp(z)
    y0 = F.normalize(torch.cross(z, x0, dim=-1), dim=-1)
    phi = torch.rand(num_joints, 1, device=device, dtype=dtype) * (2*np.pi)
    x  = F.normalize(torch.cos(phi)*x0 + torch.sin(phi)*y0, dim=-1)
    y  = torch.cross(z, x, dim=-1)

    R = torch.stack([x, y, z], dim=-1)  # columns
    return rot_to_6d(R)                 # (num_joints, 6) 

class KinematicsTreeLearner(nn.Module):
    def __init__(self, joint_list, device='cpu', freeze_design=False, is_mimic=False, mimic_arr=None, motor=None):
        super().__init__()
        self.device = device
        self.is_mimic = is_mimic

        # Actuator profile: fixes how close links may pass and how short a
        # link may be while still hosting a servo. Accepts a name or a
        # MotorSpec; None selects the default (XL330) profile.
        self.motor = motor if isinstance(motor, MotorSpec) else get_motor(motor)
        self.link_width = self.motor.link_width
        self.min_link_length = self.motor.min_link_length
        self.min_mimic_link_length = self.motor.min_mimic_link_length
        self.max_link_length = self.motor.max_link_length

        # Tree structure: root -> branch1, branch2
        self.joint_list = np.array(joint_list) # for now, assume len=3
        # Link lengths make it range from 0.01 to 0.05
        self.link_lengths = nn.Parameter(torch.abs(torch.randn(np.sum(joint_list), device=device)) * 0.04 + self.min_link_length)
        self.pre_link_lengths = nn.Parameter(torch.zeros(len(joint_list), device=device) + self.min_link_length)
        # Joint orientations (6D rotation representation, 6 params per joint)
        self.joint_orientations = torch.nn.Parameter(
            init_orientations_away(np.sum(joint_list), device=self.device, angle_min=0.8)
        )
        
        self.joint_projected_R = torch.eye(3, device=self.device).repeat(np.sum(joint_list),1,1)

        # if a joint should mimic its parent, 0-1
        J = np.sum(joint_list) - 1
        if mimic_arr is None: 
            self.is_mimic = False
            mimic_arr = np.zeros(J, dtype=bool)
        # check if mimic_arr has length J
        assert len(mimic_arr) == J, f"mimic_arr must have length {J}"
        self.mimic_arr = torch.tensor(mimic_arr, device=device, dtype=torch.bool)

        self.non_mimic_arr = torch.tensor(np.hstack([np.ones(1), ~mimic_arr]), device=device, dtype=torch.bool)
        self.mimic_offset = nn.Parameter(torch.randn((1, J), device=device))
        self.mimic_nonmajor_offset = nn.Parameter(torch.zeros((1, J), device=device))
        self.mimic_k_res = nn.Parameter(torch.ones((1, J), device=device) * 1e-2)

        self.joint_len_weights = torch.ones((1, J+1), device=device, dtype=torch.float32)
        end_idx = []
        for i in range(1, len(joint_list)):
            end_idx.append(np.sum(joint_list[:i+1]) - 1)
        self.joint_len_weights[:, end_idx] = 0.1
        # print(f"Joint length weights: {self.joint_len_weights}")

        self.freeze_design = freeze_design
        if freeze_design:
            self.link_lengths.requires_grad = False
            self.pre_link_lengths.requires_grad = False
            self.joint_orientations.requires_grad = False
            self.mimic_offset.requires_grad = False
            self.mimic_nonmajor_offset.requires_grad = False
            self.mimic_k_res.requires_grad = False

        self.process_parent_child(joint_list)

        # some buffers for forward pass
        self.register_buffer("ex", torch.tensor([1.,0.,0.], dtype=torch.float32, device=device))
        self.register_buffer("ey", torch.tensor([0.,1.,0.], dtype=torch.float32, device=device))
        self.register_buffer("ez", torch.tensor([0.,0.,1.], dtype=torch.float32, device=device))
        self.register_buffer("last_joint_sintau", torch.zeros((1, J), device=device))
        self.register_buffer("last_bennett_axis", torch.zeros((3, J), device=device))

    def process_parent_child(self, joint_list):
        # process parent-child relationships
        self.parent_child = np.arange(np.sum(joint_list))
        # root branch vertex has parent to the previous vertex
        self.parent_child[1:joint_list[0]] -= 1
        # potential bug: currently all non-root joints have parent to be on the last of root vertex
        for i in range(1, len(joint_list)):
            start_idx = np.sum(joint_list[:i])
            self.parent_child[start_idx] = joint_list[0] - 1
            self.parent_child[start_idx + 1 : (start_idx + joint_list[i])] -= 1
        self.parent_child = torch.from_numpy(self.parent_child).to(self.device)
        print(f"Parent-child relationships: {self.parent_child}")

    def joint_opt(self, contact_points, traj_indices, init_joint_angles=None, freeze_design=False, unfreeze_design_iter=-1, steps=1000, lr=1e-2, design_lr=1e-4, max_traj=-1, print_flag=True, print_every=1000, return_col_loss=False, reduction='sum', return_init=False):
        '''
        joint_opt based on batch of trajectories
        '''
        N = contact_points.shape[0]
        total_joints = np.sum(self.joint_list)
        dist_weight = 1e4
        length_weight = 1e-6
        mimic_weight = 1e0
        collision_weight = 1e4
        joint_weight = 1e-2

        mimic_k_res_min = 1e-3

        init_info = {
            'joint_angles': None,
            'link_lengths': None,
            'pre_link_lengths': None,
            'joint_orientations': None,
            'mimic_offset': None,
            'mimic_nonmajor_offset': None,
            'mimic_k_res': None,
        }

        if max_traj > 1: traj_indices = traj_indices[:max_traj, :]
        traj_indices = traj_indices.tolist()

        if init_joint_angles is None:
            joint_angles = nn.Parameter(torch.zeros((N, total_joints), device=self.device))
            if self.is_mimic:
                with torch.no_grad():
                    alt = (1 - 2 * (torch.arange(total_joints, device=self.device) % 2)).to(joint_angles.dtype)  # [+1,-1,+1,...]
                    flip = (torch.randint(0, 2, (1,), device=self.device, dtype=joint_angles.dtype) * 2 - 1)     # {-1,+1}
                    joint_angles.copy_((alt * flip * MIN_JOINT_ANGLE).expand(N, -1)) 
        else:
            assert init_joint_angles.shape == (total_joints,), f"init_joint_angles must have shape {total_joints}"
            joint_angles = nn.Parameter(init_joint_angles.unsqueeze(0).repeat(N, 1).to(self.device))
            if print_flag:
                print(f"Initialized joint angles: {init_joint_angles}")

        if not freeze_design:
            link_optimizer = optim.AdamW([self.link_lengths, self.pre_link_lengths], lr=design_lr, weight_decay=0)
            orient_optimizer = optim.AdamW([self.joint_orientations], lr=0.5*design_lr, weight_decay=0)
            link_scheduler = optim.lr_scheduler.StepLR(link_optimizer, step_size=1000, gamma=0.9)
            orient_scheduler = optim.lr_scheduler.StepLR(orient_optimizer, step_size=1000, gamma=0.9)
        joint_optimizer = optim.AdamW([joint_angles], lr=lr, weight_decay=0)
        joint_scheduler = optim.lr_scheduler.StepLR(joint_optimizer, step_size=1000, gamma=0.9)

        if self.is_mimic and not freeze_design:
            mimic_optimizer = optim.AdamW([self.mimic_k_res, self.mimic_offset], lr=0.5*design_lr, weight_decay=0)
            mimic_scheduler = optim.lr_scheduler.StepLR(mimic_optimizer, step_size=1000, gamma=0.9)

        num_converged = 0
        axis_y = torch.tensor([[0., 0.7071, 0.7071]], device=self.device).T
        ik_iter = 1
        prev_time = time.time()
        # repeat the non-mimic array vertically with shape joint_angles.shape[0]
        mimic_arr_full = (~self.non_mimic_arr).to(self.device)  

        init_info['joint_angles'] = joint_angles.detach().cpu().numpy()
        init_info['link_lengths'] = self.link_lengths.detach().cpu().numpy()
        init_info['pre_link_lengths'] = self.pre_link_lengths.detach().cpu().numpy()
        init_info['joint_orientations'] = self.joint_orientations.detach().cpu().numpy()
        init_info['mimic_offset'] = self.mimic_offset.detach().cpu().numpy()
        init_info['mimic_nonmajor_offset'] = self.mimic_nonmajor_offset.detach().cpu().numpy()
        init_info['mimic_k_res'] = self.mimic_k_res.detach().cpu().numpy()

        for step in range(int(steps)):
            if not freeze_design:
                link_optimizer.zero_grad()
                orient_optimizer.zero_grad()
            joint_optimizer.zero_grad()
            if self.is_mimic and not freeze_design: mimic_optimizer.zero_grad()

            if self.is_mimic:
                pred, eff_angles, seg_ends, ranges, axes_list = self.forward_mimic_with_segments(joint_angles)
            else:
                pred, seg_ends, ranges, eff_angles, axes_list = self.forward_with_segments(joint_angles)
            dist_loss = 0
            if reduction == 'sum':
                dist_loss = dist_weight * (torch.abs(pred - contact_points)).sum()
            elif reduction == 'mean':
                dist_loss = dist_weight * (torch.abs(pred - contact_points)).mean()
            else:
                raise ValueError(f"Invalid reduction: {reduction}")
            smoothness_loss = ((eff_angles[1:, :] - eff_angles[:-1, :]) ** 2).mean()

            tracking_loss = dist_loss 
            joint_loss = 0.0
            if not freeze_design:
                joint_loss = torch.mean(((eff_angles[0, :] - MIN_JOINT_ANGLE) **2) * mimic_arr_full) * joint_weight
                joint_loss += smoothness_loss * 1e-2
                actual_angles = eff_angles[:, 1:]
                if self.is_mimic:
                    actual_angles += self.mimic_nonmajor_offset
                    joint_loss += torch.relu((MIN_JOINT_ANGLE - torch.abs(actual_angles))).sum() * joint_weight
                    joint_loss += torch.relu((torch.abs(actual_angles) - (torch.pi - MIN_JOINT_ANGLE))).sum() * joint_weight
                    mins, _ = torch.min(actual_angles, dim=0)
                    maxs, _ = torch.max(actual_angles, dim=0)
                    joint_loss += torch.relu(-(mins * maxs)).mean() 
            
            mimic_loss = 0.0
            if self.is_mimic and not freeze_design:
                mimic_loss += torch.sum(self.mimic_offset ** 2) * 1e-6
                mimic_loss += torch.sum(self.mimic_nonmajor_offset ** 2) * 1e-6
                mimic_loss += torch.sum((self.mimic_k_res - mimic_k_res_min) ** 2) * 1e-6
                # try new mimic loss
                sin_tau = get_sin_tau_parent(axes_list)

                mimic_k = sin_tau[1:] + self.mimic_k_res      # broadcast (1,J) over B
                mimic_loss += F.mse_loss(self.link_lengths[:-1] * mimic_k[0, :] * self.mimic_arr, self.mimic_arr * (self.min_mimic_link_length+0.02), reduction='mean') * 1e2
                mimic_loss += torch.sum(torch.relu(self.min_mimic_link_length - (self.link_lengths[:-1] * mimic_k)*self.mimic_arr)) * 1e3
                mimic_loss += torch.mean(torch.abs(axes_list[1:, :].T.abs() - axis_y)*self.mimic_arr) * 1e0


            # collision loss using pairwise segment distances (reuse FK segments)
            collision_loss = self.compute_collision_loss_from_segments(seg_ends, ranges)

            total_loss = tracking_loss 
            total_loss += joint_loss
            if not freeze_design:
                total_loss += length_weight * ((self.link_lengths * self.joint_len_weights).sum() + self.pre_link_lengths.sum())
                total_loss += mimic_loss*mimic_weight
            total_loss += collision_weight * collision_loss

            total_loss.backward()

            if (not freeze_design) and (step > unfreeze_design_iter):
                link_optimizer.step()
                link_scheduler.step()
                if step > ik_iter:
                    orient_optimizer.step()
                    orient_scheduler.step()
            joint_optimizer.step()
            joint_scheduler.step()
            if (self.is_mimic and not freeze_design) and (step > unfreeze_design_iter):
                if step > ik_iter:
                    mimic_optimizer.step()
                    mimic_scheduler.step()

            # Clamp to reasonable bounds to prevent parameter explosion
            self.link_lengths.data.clamp_(self.min_link_length, self.max_link_length)
            self.pre_link_lengths.data.clamp_(self.min_link_length, self.max_link_length)
            joint_angles.data.clamp_(-3.14159, 3.14159)

            if self.is_mimic:
                self.mimic_k_res.data.clamp_(mimic_k_res_min, 10.0)

            if print_flag and (step % print_every == 0 or step == steps - 1):
                curr_time = time.time()
                print(f"  Step {step}: Time taken: {curr_time - prev_time:.2f} seconds")
                prev_time = curr_time

                frame_losses = torch.sum(torch.abs(pred - contact_points), dim=(1, 2))  # [N]
                frame_finger_losses = torch.norm(pred - contact_points, dim=2)
                max_loss = frame_losses.max().item()
                min_loss = frame_losses.min().item()
                avg_loss = frame_losses.mean().item()
                num_converged = (frame_losses < 2e-3).sum().item()
                percent_converged_all = 100.0 * num_converged / N
                print(f"  Step {step}: Total Loss {total_loss.item():.6f}, Min {min_loss:.6f}, Max {max_loss:.6f}, Converged: {percent_converged_all:.3f}%")
                # print percent converged per finger
                thumb_converged = (frame_finger_losses[:, 0] < 1e-3).sum().item()
                index_converged = (frame_finger_losses[:, 1] < 1e-3).sum().item()
                thumb_percent = 100.0 * thumb_converged / N
                index_percent = 100.0 * index_converged / N
                print(f"           Thumb converged: {thumb_percent:.3f}%")
                print(f"           Index converged: {index_percent:.3f}%")
                # also print mean/std error per finger (previous behavior)
                thumb_err_norm = frame_finger_losses[:, 0].detach().cpu().numpy()
                index_err_norm = frame_finger_losses[:, 1].detach().cpu().numpy()
                all_err_norm = np.concatenate([thumb_err_norm, index_err_norm], axis=0)
                print(f"           Thumb error mean: {np.array2string(thumb_err_norm.mean(), formatter={'float_kind':lambda x: '%.6f' % x})}, std: {np.array2string(thumb_err_norm.std(), formatter={'float_kind':lambda x: '%.6f' % x})}")
                print(f"           Index error mean: {np.array2string(index_err_norm.mean(), formatter={'float_kind':lambda x: '%.6f' % x})}, std: {np.array2string(index_err_norm.std(), formatter={'float_kind':lambda x: '%.6f' % x})}")
                print(f"           All error mean: {np.array2string(all_err_norm.mean(), formatter={'float_kind':lambda x: '%.6f' % x})}, std: {np.array2string(all_err_norm.std(), formatter={'float_kind':lambda x: '%.6f' % x})}")

                print(f"           Link lengths: {np.array2string(self.link_lengths.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
                print(f"           Pre-link lengths: {np.array2string(self.pre_link_lengths.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
                print(f"           Axis params: {np.array2string(axes_list.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
                if self.is_mimic and not freeze_design:
                    print(f"Mimic loss: {mimic_loss.item():.5f}")
                    print(f"           Sin tau: {np.array2string(get_sin_tau_parent(axes_list).detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
                    print(f"           Mimic k: {np.array2string(mimic_k.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
                    print(f"           Mimic offset: {np.array2string(self.mimic_offset.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
                    print(f"           Mimic nonmajor offset: {np.array2string(self.mimic_nonmajor_offset.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
                    print(f"           Non major mimic link: {np.array2string((self.link_lengths[:-1] * mimic_k * self.mimic_arr).detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
                full_mimic_arr = torch.ones((total_joints,), device=self.device, dtype=torch.bool)
                print(f"           Angle min: {np.array2string(np.min((eff_angles * full_mimic_arr).detach().cpu().numpy(), axis=0), formatter={'float_kind':lambda x: '%.3f' % x})}")
                print(f"           Angle max: {np.array2string(np.max((eff_angles * full_mimic_arr).detach().cpu().numpy(), axis=0), formatter={'float_kind':lambda x: '%.3f' % x})}")
                print(f"           Joint angle 0: {eff_angles[0, :].detach().cpu().numpy()}")
                print(f"           Collision loss (unweighted): {collision_loss.item():.5f}")
            
            if tracking_loss.item() < 1e-7:
                print(f"Joint opt converged at step {step}")
                break
        if self.is_mimic:
            self.mimic_k_res.data.clamp_(mimic_k_res_min, 10.0)
            self.axes_list = axes_list
            self.sin_tau = get_sin_tau_parent(axes_list)
            self.mimic_k = self.sin_tau[1:] + self.mimic_k_res

        if return_col_loss:
            if return_init:
                return eff_angles.detach().cpu().numpy(), (total_loss.detach().cpu().numpy() - collision_loss.detach().cpu().numpy()), num_converged, collision_loss.detach().cpu().numpy(), init_info
            return eff_angles.detach().cpu().numpy(), (total_loss.detach().cpu().numpy() - collision_loss.detach().cpu().numpy()), num_converged, collision_loss.detach().cpu().numpy()
        else:
            return eff_angles.detach().cpu().numpy(), total_loss.detach().cpu().numpy(), num_converged

    def forward_mimic_with_segments(self, _curr_joint_angles):
        total_joints = np.sum(self.joint_list)
        assert _curr_joint_angles.shape[1] == total_joints

        curr_joint_angles = _curr_joint_angles * (self.non_mimic_arr)
        pred, seg_ends, ranges, eff_angles, axes_list = self.forward_with_segments(curr_joint_angles)
        return pred, eff_angles, seg_ends, ranges, axes_list
    
    def compute_chain_effective_thetas(self, j, parent_angle, child_angle, axes):
        if j == 0: return child_angle
        if not self.is_mimic: return child_angle
        if not self.mimic_arr[j-1]: return child_angle

        joint_sintau = get_sin_tau_parent(axes)
        k = 1 / (self.mimic_k_res[0, j-1] + joint_sintau)
        k.clamp_(min=1e-6, max=10.0)
        f = self.mimic_offset[0, j-1]
        return f - 2.0 * torch.atan2(k * torch.sin(0.5 * parent_angle), torch.cos(0.5 * parent_angle))

    def forward_with_segments(self, joint_angles):
        """FK and segment extraction in one pass.
        Returns:
          pred: (B,2,3)
          seg_ends: (B,L,2,3)
          ranges: dict with 'root','b1','b2' -> (start,end)
        """
        B = joint_angles.shape[0]
        eff_angles = joint_angles.detach().clone()
        axes_list = torch.zeros((self.joint_list.sum(), 3), device=self.device)

        # Root chain
        root_segs, root_end_pos, root_end_rot, eff_angles[:, :self.joint_list[0]], axes_list[:self.joint_list[0], :] = self._chain_segments(
            start_idx=0,
            angles=joint_angles[:,:self.joint_list[0]],
            num_nodes=self.joint_list[0],
            pre_link_len=self.pre_link_lengths[0],
            start_pos=torch.zeros((B, 3), device=self.device),
            start_rot=torch.eye(3, device=self.device).unsqueeze(0).repeat(B, 1, 1)
        )
        ranges = {}
        ranges['root'] = (0, root_segs.shape[1])

        # Branch 1
        b1_start = self.joint_list[0]
        b1_segs, b1_end_pos, _, eff_angles[:, b1_start:b1_start + self.joint_list[1]], axes_list[b1_start:b1_start + self.joint_list[1], :] = self._chain_segments(
            start_idx=b1_start,
            angles=joint_angles[:,b1_start:b1_start + self.joint_list[1]],
            num_nodes=self.joint_list[1],
            pre_link_len=self.pre_link_lengths[1],
            start_pos=root_end_pos,
            start_rot=root_end_rot
        )
        ranges['b1'] = (ranges['root'][1], ranges['root'][1] + b1_segs.shape[1])

        # Branch 2
        b2_start = self.joint_list[0] + self.joint_list[1]
        b2_segs, b2_end_pos, _, eff_angles[:, b2_start:b2_start + self.joint_list[2]], axes_list[b2_start:b2_start + self.joint_list[2], :] = self._chain_segments(
            start_idx=b2_start,
            angles=joint_angles[:,b2_start:b2_start + self.joint_list[2]],
            num_nodes=self.joint_list[2],
            pre_link_len=self.pre_link_lengths[2],
            start_pos=root_end_pos,
            start_rot=root_end_rot
        )
        ranges['b2'] = (ranges['b1'][1], ranges['b1'][1] + b2_segs.shape[1])

        seg_ends = torch.cat([root_segs, b1_segs, b2_segs], dim=1)
        pred = torch.stack([b1_end_pos, b2_end_pos], dim=1)
        return pred, seg_ends, ranges, eff_angles, axes_list
 
    def compute_collision_loss_from_segments(self, seg_ends, ranges):
        """Compute collision penalty using provided segments and ranges to avoid extra FK."""
        B, L, _, _ = seg_ends.shape
        if L <= 1:
            return torch.tensor(0.0, device=self.device)

        mask_keep = torch.ones((B, L, L), dtype=torch.bool, device=self.device)

        def drop_adj(s, e):
            for i in range(s, max(s, e - 1)):
                mask_keep[:, i, i + 1] = False
                mask_keep[:, i + 1, i] = False

        drop_adj(*ranges['root'])
        drop_adj(*ranges['b1'])
        drop_adj(*ranges['b2'])

        root_s, root_e = ranges['root']
        if root_e > root_s:
            root_last = root_e - 1
            for branch in ['b1', 'b2']:
                b_s, b_e = ranges[branch]
                if b_e > b_s:
                    mask_keep[:, root_last, b_s] = False
                    mask_keep[:, b_s, root_last] = False

        # Drop adjacency across branch starts (both start from same root joint)
        b1_s, b1_e = ranges['b1']
        b2_s, b2_e = ranges['b2']
        if b1_e > b1_s and b2_e > b2_s:
            mask_keep[:, b1_s, b2_s] = False
            mask_keep[:, b2_s, b1_s] = False

        # Further drop pairs that share any endpoint (joint meeting)
        tol = 1e-7
        starts = seg_ends[:, :, 0, :]   # (B,L,3)
        ends   = seg_ends[:, :, 1, :]   # (B,L,3)
        ss = (starts[:, :, None, :] - starts[:, None, :, :]).pow(2).sum(-1) < tol*tol
        se = (starts[:, :, None, :] - ends[:, None, :, :]).pow(2).sum(-1) < tol*tol
        es = (ends[:, :, None, :] - starts[:, None, :, :]).pow(2).sum(-1) < tol*tol
        ee = (ends[:, :, None, :] - ends[:, None, :, :]).pow(2).sum(-1) < tol*tol
        shares_endpoint = ss | se | es | ee
        mask_keep = mask_keep & (~shares_endpoint)

        d_seg = segment_pairwise_dist(seg_ends, mask_keep=mask_keep, mask_value=1.0)
        penalty = torch.relu(self.link_width - d_seg).sum()

        return penalty

    def _chain_segments(self, start_idx, angles, num_nodes, pre_link_len, start_pos, start_rot):
        """Produce segment endpoints for a single chain. Returns segs, end_pos, end_rot."""
        B = angles.shape[0]
        pos = start_pos.clone()
        rot = start_rot.clone()
        chain_segs = []
        axes_list = torch.zeros((num_nodes, 3), device=self.device)
        eff_angles = angles.clone()
        parent_angle = angles[:, 0]

        for i in range(num_nodes):
            idx = start_idx + i
            joint_6d = self.joint_orientations[idx].unsqueeze(0)
            R_joint = rotation_6d_to_matrix(joint_6d)

            if idx > 0 and self.mimic_arr[idx-1]:
                R_joint = bring_childZ_into_plane_perp_ex(R_joint, self.ex)
            axes_list[i, :] = R_joint[:, :, 2]
            rot = rot @ R_joint[0]

            # Apply pre-link BEFORE the joint rotation about Z, but after orientation, only for first joint
            if i == 0 and pre_link_len > 0:
                link = pre_link_len
                link_vec = torch.stack([-link, torch.zeros_like(link), torch.zeros_like(link)], dim=0).unsqueeze(0).repeat(B, 1)
                start = pos
                end = start + (rot @ link_vec.unsqueeze(-1)).squeeze(-1)
                chain_segs.append(torch.stack([start, end], dim=1))
                pos = end

            theta = angles[:, i] if idx == 0 else self.compute_chain_effective_thetas(idx, parent_angle, angles[:, i], R_joint[:, 2])
            R_z = Rz_T(theta)
            rot = rot @ R_z
            eff_angles[:, i] = theta
            parent_angle = theta
            with torch.no_grad():
                self.joint_projected_R[idx, :, :] = R_joint

            link = self.link_lengths[idx]
            link_vec = torch.stack([-link, torch.zeros_like(link), torch.zeros_like(link)], dim=0).unsqueeze(0).repeat(B, 1)
            start = pos
            end = start + (rot @ link_vec.unsqueeze(-1)).squeeze(-1)
            chain_segs.append(torch.stack([start, end], dim=1))
            pos = end

        if len(chain_segs) == 0:
            segs = torch.zeros((B, 0, 2, 3), device=self.device)
        else:
            segs = torch.stack(chain_segs, dim=1)
        return segs, pos, rot, eff_angles, axes_list

    def save_joint_angles(self, seq_name, out_dir, joint_angles=None, axes_list=None, seed=None, tree_struct=None, mimic_arr=None, total_loss=None, num_converged=None, traj_indices=None, file_names=None, design_only=False, suffix=None):
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        save_names = []

        if file_names is None:
            file_names = [seq_name]

        if design_only:
            fname = append_fname("design", seed, tree_struct, mimic_arr, total_loss, num_converged)
            save_names.append(fname)
        else:
            for i in range(len(file_names)):
                fname = append_fname(file_names[i], seed, tree_struct, mimic_arr, total_loss, num_converged, suffix)
                save_names.append(fname)

        for i in range(len(save_names)):
            s, e = traj_indices[i]
            print(f"Saving joint angles for {save_names[i]} from {s} to {e}")
            joint_file = os.path.join(resolve_data_path(out_dir), f"{save_names[i]}.npz")
            if design_only:
                joint_file = os.path.join(curr_dir, "..", "output", f"{save_names[i]}.npz")

            if not os.path.exists(os.path.dirname(joint_file)):
                os.makedirs(os.path.dirname(joint_file))
            
            # Convert 6D joint orientations to quaternions for easier use
            J = self.joint_orientations.shape[0]
            joint_quaternions = [None] * J
            joint_axes = [None] * J
            # Rotation from ktree (Z-up) to visual (Warp Y-up, with empirical mapping)
            for j in range(self.joint_orientations.shape[0]):
                joint_6d = self.joint_orientations[j].detach().cpu().numpy()
                # Convert 6D to rotation matrix
                R_joint = rotation_6d_to_matrix(torch.from_numpy(joint_6d).unsqueeze(0)).squeeze(0).numpy()
                # Convert rotation matrix to quaternion
                rot = R.from_matrix(R_joint)
                quat = rot.as_quat()  # [x, y, z, w] format
                # Compose with visual transform
                joint_quaternions[j] = quat
                joint_axes[j] = np.array([0.0, 0.0, 1.0])
                if j > 0 and self.mimic_arr[j-1]:
                    q = R.from_matrix(self.joint_projected_R[j].detach().cpu().numpy()).as_quat()
                    joint_quaternions[j] = q
            joint_quaternions = np.array(joint_quaternions)
            joint_axes = np.array(joint_axes)

            this_joint_angles = joint_angles[s:e, :]

            # === 4) Save with CPU numpy arrays ===
            def _to_np(x):
                if x is None:
                    print(f"x is None")
                    return None
                if torch.is_tensor(x):
                    return x.detach().cpu().numpy()
                return np.array(x)

            mimic_k = self.mimic_k_res + get_sin_tau_parent(axes_list)[1:]
            np.savez(joint_file,
                    joint_angles=_to_np(this_joint_angles),
                    joint_list=_to_np(self.joint_list),
                    motor=self.motor.name,
                    link_lengths=_to_np(self.link_lengths),
                    pre_link_lengths=_to_np(self.pre_link_lengths),
                    joint_quaternions=joint_quaternions,
                    joint_axes=joint_axes,
                    axis_params=_to_np(self.joint_projected_R[:, :, 2]),
                    mimic_arr=_to_np(self.mimic_arr) if self.is_mimic else None,
                    mimic_offset=_to_np(self.mimic_offset) if self.is_mimic else None,
                    mimic_nonmajor_offset=_to_np(self.mimic_nonmajor_offset) if self.is_mimic else None,
                    mimic_k=_to_np(mimic_k) if self.is_mimic else None,
                    mimic_k_res=_to_np(self.mimic_k_res) if self.is_mimic else None,)
            
            print(f"Saved kinematics tree data: {joint_angles.shape[0]} frames, {np.sum(self.joint_list)} joints, to file {joint_file}")
            return

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Optimize kinematics tree')
    parser.add_argument('--seq_name', type=str, required=True, help='Path to contact data file')
    parser.add_argument('--contact_file_path', type=str, default=None, help='Path to contact data file')
    parser.add_argument('--data_dir', type=str, default='oakink_contact_tip',
                        help='Contact-trajectory directory: bare name under data/, or a path')
    parser.add_argument('--start_frame', type=int, default=0, help='Start frame (default: 0)')
    parser.add_argument('--end_frame', type=int, default=-1, help='End frame (default: all frames)')
    parser.add_argument('--tree_struct', type=str, default='1-2-3', help='Tree structure: root-branch1-branch2')
    parser.add_argument('--mimic_arr', type=str, default=None, help='Mimic array: 0/1 for each joint, no spaces')
    parser.add_argument('--lr', type=float, default=5e-3, help='Learning rate')
    parser.add_argument('--design_lr', type=float, default=5e-3, help='Design learning rate')
    parser.add_argument('--side', type=str, default='rh', help='Side: rh/lh')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--steps', type=int, default=2e4, help='Number of optimization steps')
    parser.add_argument('--reduction', type=str, default='sum', help='Reduction: sum/mean')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use (cpu/cuda)')
    parser.add_argument('--opt_design_only', action='store_true', help='Only optimize design variables')
    parser.add_argument('--unfreeze_design_iter', type=int, default=-1, help='Unfreeze design variables at this iteration')
    parser.add_argument('--save', action='store_true', help='Save results')
    parser.add_argument('--save_design', action='store_true', help='Save design variables')
    parser.add_argument('--load_design', type=str, default=None, help='Load design variables from file')
    parser.add_argument('--out_dir', type=str, default='ktree_rotbnt',
                        help='Output subdirectory under data/ (or a path)')
    add_motor_arg(parser)

    args = parser.parse_args()
    if args.save_design:
        assert args.opt_design_only, "opt_design_only must be True when save_design is True"

    seed = args.seed
    if seed == -1:
        seed = np.random.randint(0, 1000000)

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    print(f"Using seed: {seed}")
    torch.autograd.set_detect_anomaly(True)

    frame_skip = 3 if args.opt_design_only else -1
    max_traj = -1
    is_random_traj = False

    tree_struct = args.tree_struct
    if args.load_design:
        tree_struct = args.load_design.split('_tree')[1].split('_')[0]
        print(f"Loaded tree structure: {tree_struct}")

    contact_points, traj_indices, file_names = load_contact_data(args.seq_name, args.start_frame, args.end_frame, max_traj=max_traj, side=args.side, frame_skip=frame_skip, random_traj=is_random_traj, data_dir=args.data_dir, contact_file_path=args.contact_file_path)
    contact_points = torch.from_numpy(contact_points).to(torch.float32).to(args.device)
    joint_list = np.array([int(x) for x in tree_struct.split('-')])
    print(f"Tree structure: {joint_list}")

    mimic_arr = None
    is_mimic = True
    if args.mimic_arr is not None:
        mimic_arr = np.array([int(x) for x in args.mimic_arr], dtype=bool)
        print(f"Mimic array: {mimic_arr}")
        # check if mimic_arr is only 0s or 1s
        assert np.all((mimic_arr == 0) | (mimic_arr == 1)), "Mimic array must be only 0s or 1s"
        assert len(mimic_arr) == np.sum(joint_list) - 1, f"Mimic array must have length {np.sum(joint_list) - 1}"
        if np.sum(mimic_arr) == 0:
            mimic_arr = None

    if mimic_arr is None or args.mimic_arr is None:
        is_mimic = False

    freeze_design = False if not args.load_design else True
    if args.unfreeze_design_iter > 0:
        freeze_design = False
    motor_spec = get_motor(args.motor)
    print(f"Actuator: {motor_spec.summary()}")
    if motor_spec.provenance:
        print(f"  {motor_spec.provenance}")
    model = KinematicsTreeLearner(joint_list, device=args.device, freeze_design=freeze_design, is_mimic=is_mimic, mimic_arr=mimic_arr, motor=motor_spec)
    
    joint_angles = None
    if args.load_design:
        joint_angles = load_design(model, args.load_design, is_mimic=is_mimic)
        freeze_design = True
        joint_angles = joint_angles[0, :]
    if args.unfreeze_design_iter > 0:
        freeze_design = False
    print(f"Freeze design: {freeze_design}")
    
    start_time = time.time()
    joint_angles, total_loss, num_converged = model.joint_opt(contact_points, traj_indices, init_joint_angles=joint_angles, freeze_design=freeze_design, unfreeze_design_iter=args.unfreeze_design_iter, steps=args.steps, lr=args.lr, design_lr=args.design_lr, reduction=args.reduction)
    end_time = time.time()
    print(f"Time taken for joint optimization: {end_time - start_time:.2f} seconds")
    
    print(f"joint_angles 0: {np.array2string(joint_angles[0, :], formatter={'float_kind':lambda x: '%.3f' % x})}")
    pred, eff_angles, seg_ends, ranges, axes_list = model.forward_mimic_with_segments(torch.tensor(joint_angles, device=args.device))
    print(f"seg_ends: {seg_ends[0, :, 0, :]}")
    print(f"contact_points: {contact_points[0, :]}")
    
    # Save results
    if args.save or args.save_design:
        model.save_joint_angles(args.seq_name, args.out_dir, eff_angles.detach().cpu().numpy(), axes_list, seed, args.tree_struct, args.mimic_arr, total_loss, num_converged, traj_indices, file_names, args.opt_design_only)

    print(f"Date and time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Link lengths: {np.array2string(model.link_lengths.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
    print(f"Pre-link lengths: {np.array2string(model.pre_link_lengths.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
    print(f"eff_angles 0: {np.array2string(eff_angles[0, :].detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
    if model.is_mimic:
        print(f"Mimic multiplier: {np.array2string(model.mimic_k_res.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
        print(f"Mimic axis: {np.array2string(model.joint_projected_R[:, :, 2].detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
        print(f"Mimic offset: {np.array2string(model.mimic_offset.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
        print(f"Non major mimic link: {np.array2string(model.link_lengths[:-1].detach().cpu().numpy() * model.mimic_k.detach().cpu().numpy() * model.mimic_arr.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")