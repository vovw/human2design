import numpy as np
from numpy.linalg import norm
from scipy.spatial.transform import Rotation as R

def unit(v):
    v = np.asarray(v, float)
    n = norm(v)
    if n < 1e-12:
        raise ValueError("Axis direction cannot be zero.")
    return v / n

def rot_about_axis(axis, angle):
    a = unit(axis); x,y,z = a
    c = np.cos(angle); s = np.sin(angle); C = 1 - c
    return np.array([
        [c + x*x*C,   x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, c + y*y*C,   y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, c + z*z*C]
    ])

def angle_between(u, v):
    return float(np.arccos(np.clip(np.dot(unit(u), unit(v)), -1.0, 1.0)))

def line_distance(pA, uA, pB, uB):
    # shortest distance between skew lines
    n = np.cross(unit(uA), unit(uB)); nn = norm(n)
    if nn < 1e-10:  # parallel → use distance from pB to line A
        return norm(np.cross((pB - pA), unit(uA)))
    n = n / nn
    return abs(np.dot((pB - pA), n))

def plane_x_from_worldX(z_axis):
    """
    Choose the joint's +X as the projection of world +X onto the plane ⟂ z.
    Falls back to world +Y if +X is nearly parallel to z.
    """
    z = unit(z_axis)
    ex = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(ex, z)) > 0.97:
        ex = np.array([0.0, 1.0, 0.0])
    x0 = ex - np.dot(ex, z) * z
    x0 = unit(x0)
    return x0

def T_from_xyz_rpy(xyz, rpy):
    T = np.eye(4)
    # URDF uses fixed-axis roll-pitch-yaw (X-Y-Z) in radians.
    # Use intrinsic 'xyz' order matching URDF's rpy convention.
    T[:3, :3] = R.from_euler('xyz', [rpy[0], rpy[1], rpy[2]], degrees=False).as_matrix()
    T[:3, 3] = xyz
    return T