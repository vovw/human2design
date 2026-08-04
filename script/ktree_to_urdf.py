import numpy as np
import torch
import argparse
import os
from scipy.spatial.transform import Rotation as R
import xml.etree.ElementTree as ET
from xml.dom import minidom

from script.motors import MotorSpec, add_motor_arg, get_motor

class URDFGenerator:
    """
    Generates a URDF file from a kinematics tree data file using XML tools.

    The URDF is constructed with a base 'wrist' link, a root chain,
    and two branches originating from the end of the root chain.
    """

    def __init__(self, ktree_npz_path, motor=None):
        """
        Initializes the URDFGenerator with data from a .npz file.

        Args:
            ktree_npz_path (str): Path to the .npz file containing the kinematics tree data.
            motor: Actuator profile name or MotorSpec. When None, the profile
                recorded in the design file is used; designs written before
                motors were configurable fall back to the default profile.
        """
        try:
            data = np.load(ktree_npz_path, allow_pickle=True)
            self.joint_list = data['joint_list']
            self.link_lengths = data['link_lengths']
            self.joint_quaternions = data['joint_quaternions']  # Expected format: [x, y, z, w]
            self.joint_axes = data['joint_axes']
            self.joint_angles = data['joint_angles']
            self.pre_link_lengths = data['pre_link_lengths']
            # Optional mimic data
            self.mimic_arr = data.get('mimic_arr', None)
            self.mimic_multiplier = data.get('mimic_multiplier', None)
            self.mimic_offset = data.get('mimic_offset', None)

            print(f"link lengths: {self.link_lengths}")            
            print(f"pre_link lengths: {self.pre_link_lengths}")
            print(f"joint quaternions: {self.joint_quaternions}")
            print(f"original joint angle 0: {self.joint_angles[0, :]}")

            # Normalize and detect mimic
            self.has_mimic = False
            if isinstance(self.mimic_arr, np.ndarray) and self.mimic_arr.dtype != object and self.mimic_arr.size > 0:
                self.mimic_arr = self.mimic_arr.astype(np.float32, copy=False).ravel()
                self.has_mimic = bool(self.mimic_arr.sum() > 0)
            else:
                self.mimic_arr = None
            def _norm_optional(x):
                if isinstance(x, np.ndarray) and x.dtype != object:
                    return x.astype(np.float32, copy=False).ravel()
                return None
            self.mimic_multiplier = _norm_optional(self.mimic_multiplier)
            self.mimic_offset = _norm_optional(self.mimic_offset)

            # Prefer an explicitly requested motor, else the one the design was
            # optimized for, else the default profile.
            if motor is None:
                motor = self._motor_from_design(data)
            self.motor = motor if isinstance(motor, MotorSpec) else get_motor(motor)
            print(f"Actuator: {self.motor.summary()}")

            print(f"Successfully loaded kinematics tree data from {ktree_npz_path}")
        except Exception as e:
            print(f"Error loading data from {ktree_npz_path}: {e}")
            raise

    @staticmethod
    def _motor_from_design(data):
        """Read the actuator name recorded by ktree_rotbnt_offsetfix, if any."""
        if 'motor' not in getattr(data, 'files', []):
            return None
        raw = data['motor']
        name = str(raw.item() if getattr(raw, 'ndim', 0) == 0 else raw)
        return name if name and name != 'None' else None

    def generate_urdf_tree(self, robot_name="kinematic_tree"):
        """
        Generates the complete URDF as an ElementTree object.

        Args:
            robot_name (str): The name of the robot for the URDF.

        Returns:
            xml.etree.ElementTree.Element: The root element of the URDF tree.
        """
        root = ET.Element('robot', name=robot_name)

        # Add a fixed world link and a wrist link to attach the tree to
        ET.SubElement(root, 'link', name='world')
        wrist_link = ET.SubElement(root, 'link', name='wrist')
        visual = ET.SubElement(wrist_link, 'visual')
        geometry = ET.SubElement(visual, 'geometry')
        ET.SubElement(geometry, 'sphere', radius='0.005')

        world_to_wrist = ET.SubElement(root, 'joint', name='world_to_wrist', type='fixed')
        ET.SubElement(world_to_wrist, 'parent', link='world')
        ET.SubElement(world_to_wrist, 'child', link='wrist')
        ET.SubElement(world_to_wrist, 'origin', xyz='0 0 0', rpy='0 0 0')

        total_joints = sum(self.joint_list)
        link_names = [f"link_{i}" for i in range(total_joints)]

        # --- Generate all link definitions first ---
        for i in range(total_joints):
            self._add_link(root, link_names[i], self.link_lengths[i])

        # --- Generate joint definitions for the kinematic chains ---
        # Root chain
        parent_link = "wrist"
        # Optional pre-link for root
        if self.pre_link_lengths is not None and len(self.pre_link_lengths) >= 1 and float(self.pre_link_lengths[0]) > 0:
            pre_name = "pre_root"
            parent_link = self._add_prelink(root, parent_link, pre_name, first_joint_idx=0, pre_len=float(self.pre_link_lengths[0]))
        for i in range(self.joint_list[0]):
            # For the first joint after a pre-link, zero the orientation (already applied by pre-link fixed joint)
            rpy_override = (0.0, 0.0, 0.0) if i == 0 and (self.pre_link_lengths is not None and float(self.pre_link_lengths[0]) > 0) else None
            parent_joint_idx = (i - 1) if i > 0 else None
            self._add_joint(root, i, parent_link, link_names[i], rpy_override=rpy_override, parent_joint_idx=parent_joint_idx)
            parent_link = link_names[i]
        
        root_end_link = parent_link

        # Branch 1
        b1_end_link = self._add_branch(root, root_end_link, self.joint_list[0], self.joint_list[1], link_names, branch_idx=1)
        self._add_end_effector_sphere(root, b1_end_link, 'b1', '1 0 0 1') # Red

        # Branch 2
        b2_start_idx = self.joint_list[0] + self.joint_list[1]
        b2_end_link = self._add_branch(root, root_end_link, b2_start_idx, self.joint_list[2], link_names, branch_idx=2)
        self._add_end_effector_sphere(root, b2_end_link, 'b2', '0 0 1 1') # Blue

        return root

    def print_joint_ranges(self):
        print(f"Joint angles: {self.joint_angles.min(axis=0)} to {self.joint_angles.max(axis=0)}, std: {self.joint_angles.std(axis=0)}")

    def _add_link(self, parent_element, name, length):
        """Helper to create and add a single link element.

        Each link carries one actuator, so the link is modelled as a uniform
        box with the actuator's mass and the selected profile's cross-section.
        """
        link = ET.SubElement(parent_element, 'link', name=name)

        thickness = self.motor.joint_mesh.thickness
        mass = self.motor.mass_kg
        length = float(length)
        # Uniform rectangular cuboid about its own centre: I = m(a^2+b^2)/12
        ixx = mass * (thickness ** 2 + thickness ** 2) / 12.0
        iyy = mass * (length ** 2 + thickness ** 2) / 12.0
        izz = mass * (length ** 2 + thickness ** 2) / 12.0

        inertial = ET.SubElement(link, 'inertial')
        ET.SubElement(inertial, 'origin', xyz=f"{length / 2} 0 0", rpy="0 0 0")
        ET.SubElement(inertial, 'mass', value=f"{mass:.6g}")
        ET.SubElement(inertial, 'inertia',
                      ixx=f"{ixx:.6g}", ixy="0", ixz="0",
                      iyy=f"{iyy:.6g}", iyz="0", izz=f"{izz:.6g}")

        box_size = f"{length} {thickness:.6g} {thickness:.6g}"

        visual = ET.SubElement(link, 'visual')
        ET.SubElement(visual, 'origin', xyz=f"{length / 2} 0 0", rpy="0 0 0")
        geometry_v = ET.SubElement(visual, 'geometry')
        ET.SubElement(geometry_v, 'box', size=box_size)
        material = ET.SubElement(visual, 'material', name='grey')
        ET.SubElement(material, 'color', rgba='0.5 0.5 0.5 1')

        collision = ET.SubElement(link, 'collision')
        ET.SubElement(collision, 'origin', xyz=f"{length / 2} 0 0", rpy="0 0 0")
        geometry_c = ET.SubElement(collision, 'geometry')
        ET.SubElement(geometry_c, 'box', size=box_size)

    def _add_joint(self, parent_element, joint_idx, parent_link_name, child_link_name, rpy_override=None, parent_joint_idx=None):
        """Helper to create and add a single joint element.
        If rpy_override is provided, use it instead of the joint quaternion.
        """
        joint = ET.SubElement(parent_element, 'joint', name=f"joint_{joint_idx}", type="revolute")
        
        ET.SubElement(joint, 'parent', link=parent_link_name)
        ET.SubElement(joint, 'child', link=child_link_name)

        # Get quaternion and convert to RPY
        if rpy_override is not None:
            rpy = np.array(rpy_override, dtype=float)
        else:
            quat = self.joint_quaternions[joint_idx]
            rpy = R.from_quat(quat).as_euler('xyz', degrees=False)
        rpy_str = f"{rpy[0]:.6f} {rpy[1]:.6f} {rpy[2]:.6f}"

        if parent_link_name == "wrist":
            xyz_str = "0 0 0"
        elif parent_link_name.startswith("link_"):
            parent_link_idx = int(parent_link_name.split('_')[1])
            parent_link_length = self.link_lengths[parent_link_idx]
            xyz_str = f"{parent_link_length:.6f} 0 0"
        elif parent_link_name.startswith("pre_"):
            # Use corresponding pre-link length
            pre_len = 0.0
            if parent_link_name == "pre_root":
                pre_len = float(self.pre_link_lengths[0]) if self.pre_link_lengths is not None and len(self.pre_link_lengths) > 0 else 0.0
            elif parent_link_name.startswith("pre_branch"):
                try:
                    branch_idx = int(parent_link_name.replace("pre_branch", ""))
                    pre_len = float(self.pre_link_lengths[branch_idx]) if self.pre_link_lengths is not None and len(self.pre_link_lengths) > branch_idx else 0.0
                except Exception:
                    pre_len = 0.0
            xyz_str = f"{pre_len:.6f} 0 0"
        else:
            # Fallback
            xyz_str = "0 0 0"
        
        ET.SubElement(joint, 'origin', xyz=xyz_str, rpy=rpy_str)
        
        axis = self.joint_axes[joint_idx]
        axis_str = f"{axis[0]} {axis[1]} {axis[2]}"
        ET.SubElement(joint, 'axis', xyz=axis_str)
        
        ET.SubElement(joint, 'limit',
                      effort=f"{self.motor.stall_torque_nm:.6g}",
                      velocity=f"{self.motor.no_load_speed_rad_s:.6g}",
                      lower="-3.14159", upper="3.14159")

        # Add URDF mimic if provided
        if getattr(self, 'has_mimic', False) and self.mimic_arr is not None and parent_joint_idx is not None:
            rel_idx = joint_idx - 1
            if 0 <= rel_idx < self.mimic_arr.size and self.mimic_arr[rel_idx] >= 0.5:
                mult = 1.0
                offs = 0.0
                if self.mimic_multiplier is not None and rel_idx < self.mimic_multiplier.size:
                    mult = float(self.mimic_multiplier[rel_idx])
                if self.mimic_offset is not None and rel_idx < self.mimic_offset.size:
                    offs = float(self.mimic_offset[rel_idx])
                ET.SubElement(joint, 'mimic', joint=f"joint_{parent_joint_idx}", multiplier=f"{mult}", offset=f"{offs}")
                print(f"Added mimic joint {joint_idx} to {parent_joint_idx} with multiplier {mult} and offset {offs}")

    def _add_prelink(self, parent_element, parent_link_name, pre_link_name, first_joint_idx, pre_len):
        """Add a pre-link link and a fixed joint from the parent link.
        The fixed joint applies the orientation of the first revolute's quaternion.
        """
        # Create the pre-link as a simple box link
        self._add_link(parent_element, pre_link_name, pre_len)

        # Build the fixed joint
        joint = ET.SubElement(parent_element, 'joint', name=f"joint_fixed_{pre_link_name}", type="fixed")
        ET.SubElement(joint, 'parent', link=parent_link_name)
        ET.SubElement(joint, 'child', link=pre_link_name)

        # Origin: place at end of parent link if parent is a link_*, else at parent origin
        if parent_link_name == "wrist":
            xyz_str = "0 0 0"
        else:
            parent_link_idx = int(parent_link_name.split('_')[1])
            parent_link_length = self.link_lengths[parent_link_idx]
            xyz_str = f"{parent_link_length:.6f} 0 0"

        quat = self.joint_quaternions[first_joint_idx]
        rpy = R.from_quat(quat).as_euler('xyz', degrees=False)
        rpy_str = f"{rpy[0]:.6f} {rpy[1]:.6f} {rpy[2]:.6f}"
        ET.SubElement(joint, 'origin', xyz=xyz_str, rpy=rpy_str)

        return pre_link_name

    def _add_branch(self, root, start_link, start_idx, num_joints, link_names, branch_idx=None):
        """Helper to add a kinematic branch to the URDF, with optional pre-link."""
        parent_link = start_link
        # Optional pre-link for this branch
        if branch_idx is not None and self.pre_link_lengths is not None and len(self.pre_link_lengths) > branch_idx and float(self.pre_link_lengths[branch_idx]) > 0:
            pre_name = f"pre_branch{branch_idx}"
            parent_link = self._add_prelink(root, parent_link, pre_name, first_joint_idx=start_idx, pre_len=float(self.pre_link_lengths[branch_idx]))
        for i in range(num_joints):
            joint_idx = start_idx + i
            rpy_override = (0.0, 0.0, 0.0) if i == 0 and (branch_idx is not None and self.pre_link_lengths is not None and len(self.pre_link_lengths) > branch_idx and float(self.pre_link_lengths[branch_idx]) > 0) else None
            if i == 0:
                parent_joint_idx = self.joint_list[0] - 1
            else:
                parent_joint_idx = joint_idx - 1
            self._add_joint(root, joint_idx, parent_link, link_names[joint_idx], rpy_override=rpy_override, parent_joint_idx=parent_joint_idx)
            parent_link = link_names[joint_idx]
        return parent_link

    def _add_end_effector_sphere(self, parent_element, parent_link_name, ee_name, color_rgba):
        """Adds a sphere link with a fixed joint to represent an end-effector."""
        ee_link_name = f"ee_{ee_name}"
        
        # Add link for the sphere
        ee_link = ET.SubElement(parent_element, 'link', name=ee_link_name)
        visual = ET.SubElement(ee_link, 'visual')
        geometry = ET.SubElement(visual, 'geometry')
        ET.SubElement(geometry, 'sphere', radius='0.004')
        material = ET.SubElement(visual, 'material', name=f"mat_{ee_name}")
        ET.SubElement(material, 'color', rgba=color_rgba)

        # Add fixed joint to attach sphere to the end of the parent link
        parent_link_idx = int(parent_link_name.split('_')[1])
        parent_link_length = self.link_lengths[parent_link_idx]
        xyz_str = f"{parent_link_length:.6f} 0 0"

        joint = ET.SubElement(parent_element, 'joint', name=f"joint_ee_{ee_name}", type="fixed")
        ET.SubElement(joint, 'parent', link=parent_link_name)
        ET.SubElement(joint, 'child', link=ee_link_name)
        ET.SubElement(joint, 'origin', xyz=xyz_str, rpy="0 0 0")

    def save_urdf(self, root_element, output_path, ktree_npz_path):
        """
        Saves the URDF ElementTree to a file with pretty printing.
        
        Args:
            root_element (xml.etree.ElementTree.Element): The root element of the URDF.
            output_path (str): The path to save the file to.
        """
        try:
            # Convert the ElementTree to a byte string
            rough_string = ET.tostring(root_element, 'utf-8')
            # Use minidom to parse and pretty-print the XML
            reparsed = minidom.parseString(rough_string)
            pretty_string = reparsed.toprettyxml(indent="  ")
            
            with open(output_path, 'w') as f:
                # Add a proper XML comment indicating source file
                f.write(f"<!-- Generated from {ktree_npz_path} -->\n")
                # Write the pretty-printed string, skipping the XML declaration line
                f.write('\n'.join(pretty_string.split('\n')[1:]))
            print(f"Successfully saved URDF to {output_path}")
        except Exception as e:
            print(f"Error saving URDF to {output_path}: {e}")
            raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert kinematics tree data to a URDF file.")
    parser.add_argument('--input', type=str, required=True,
                        help="Path to the input .npz file from ktree_joint.py.")
    parser.add_argument('--output', type=str, default="kinematic_tree.urdf",
                        help="Path to save the generated .urdf file.")
    parser.add_argument('--robot_name', type=str, default="kinematic_tree_hand",
                        help="Name of the robot in the URDF file.")
    parser.add_argument('--motor', type=str, default=None,
                        help="Override the actuator profile recorded in the design file.")
    args = parser.parse_args()

    # Ensure the output directory exists
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    generator = URDFGenerator(args.input, motor=args.motor)
    urdf_tree = generator.generate_urdf_tree(args.robot_name)
    out_path = args.output
    if getattr(generator, 'has_mimic', False):
        out_dir = os.path.dirname(out_path)
        base, ext = os.path.splitext(os.path.basename(out_path))
        ext = ext or ".urdf"
        out_path = os.path.join(out_dir if out_dir else '.', f"mimic_tree{ext}")
        print(f"Detected mimic joints; saving as {out_path}")
    generator.save_urdf(urdf_tree, out_path, args.input)
