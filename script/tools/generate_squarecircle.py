#!/usr/bin/env python3
import numpy as np

def circle_xz(t, center_xz, radius):
    ang = 2.0 * np.pi * t
    x = center_xz[0] + radius * np.cos(ang)
    z = center_xz[1] + radius * np.sin(ang)
    return np.stack([x, z], axis=-1)  # (T,2) -> (x,z)

def square_xz(t, center_xz, half_size):
    # Same idea as before, but in x-z plane
    s = (t * 4.0)
    edge = np.floor(s).astype(int)  # 0..3
    u = s - edge

    cx, cz = center_xz
    h = half_size

    x = np.empty_like(t)
    z = np.empty_like(t)

    # corners: (+h,+h)->(-h,+h)->(-h,-h)->(+h,-h)
    m = (edge == 0)  # top
    x[m] = cx + h + (-2*h) * u[m]
    z[m] = cz + h

    m = (edge == 1)  # left
    x[m] = cx - h
    z[m] = cz + h + (-2*h) * u[m]

    m = (edge == 2)  # bottom
    x[m] = cx - h + (2*h) * u[m]
    z[m] = cz - h

    m = (edge == 3)  # right
    x[m] = cx + h
    z[m] = cz - h + (2*h) * u[m]

    return np.stack([x, z], axis=-1)

def generate_thumb_circle_index_square_fixed_y(
    T=300,
    y_plane=-0.06,  # fixed y plane (parallel to x-z plane)
    thumb_center_xz=(-0.095, 0.045),
    thumb_radius=0.025,
    index_center_xz=(-0.135, 0.005),
    index_half_size=0.020,
    min_separation=0.020,
    close_loop=True,
):
    t = np.linspace(0.0, 1.0, T, endpoint=False)

    thumb_xz = circle_xz(t, np.array(thumb_center_xz, dtype=np.float32), float(thumb_radius))
    index_xz = square_xz(t, np.array(index_center_xz, dtype=np.float32), float(index_half_size))

    y = np.full((T, 1), float(y_plane), dtype=np.float32)

    thumb = np.concatenate([thumb_xz[:, 0:1], y, thumb_xz[:, 1:2]], axis=-1)  # (x,y,z)
    index = np.concatenate([index_xz[:, 0:1], y, index_xz[:, 1:2]], axis=-1)

    d = np.linalg.norm(thumb - index, axis=-1)
    dmin = float(d.min())
    if dmin < min_separation:
        raise ValueError(
            f"Min separation {dmin:.4f} m < {min_separation:.4f} m. "
            f"Move centers farther apart or shrink radius/square."
        )

    contact_points = np.stack([thumb, index], axis=1).astype(np.float32)

    if close_loop:
        contact_points = np.concatenate([contact_points, contact_points[:1]], axis=0)

    return contact_points

if __name__ == "__main__":
    pts = generate_thumb_circle_index_square_fixed_y()
    print("contact_points shape:", pts.shape)  # (T(+1),2,3)
    print("fixed y (thumb/index):", pts[0,0,1], pts[0,1,1])

    # Save in a familiar format
    T = pts.shape[0]
    wrist_pos = np.zeros((T, 3))
    wrist_rot = np.repeat(np.eye(3)[None, :, :], T, axis=0)
    np.savez("synthetic_circle_square_large.npz", contact_points=pts, wrist_pos=wrist_pos, wrist_rot=wrist_rot)
    print("Saved: synthetic_circle_square_large.npz")
