#!/usr/bin/env python3
"""
Deterministic high-detail mesh & PBR texture generator for the
Shaastra 2027 Caterpillar Autonomy Challenge Arena and 4WD Rover.

Generates:
  - Static STL collision meshes (sand_terrain.stl, rock_1..9.stl)
  - Static UV-mapped + vertex-normal OBJ visual meshes (sand_terrain.obj, rock_1..9.obj, cage_wheel.obj)
  - Full PBR texture sets (albedo, normal, roughness) for sand, rocks, timber walls, hazard trim, floor, and markers.

All outputs are deterministic and saved statically on disk so the arena stays
100% identical every time Gazebo opens.
"""

import math
import os
import random
import struct
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

Vec3 = Tuple[float, float, float]
Vec2 = Tuple[float, float]

# Arena dimensions strictly from Shaastra 2027 Caterpillar Autonomy Challenge PDF (Page 2)
ARENA_LENGTH_X = 9.0   # m (2.0 Starting/Construction + 5.5 Obstacle + 1.5 Excavation)
ARENA_WIDTH_Y = 5.0    # m (1.5 Construction + 3.5 Starting on the left side)
SAND_DEPTH_Z = 0.30    # m (~30 cm depth of tilled, dry sand)

# Fixed craters: (x_m, y_m, diameter_m, depth_m, rim_height_m)
CRATERS = [
    (4.00, 4.25, 0.50, 0.14, 0.028),  # Obstacle Zone top ("50cm crater" on diagram)
    (3.90, 2.40, 0.48, 0.12, 0.024),  # Obstacle Zone mid-left
    (5.95, 3.45, 0.44, 0.10, 0.020),  # Obstacle Zone right
    (8.15, 2.40, 0.45, 0.10, 0.020),  # Excavation Zone crater shown on diagram
]

# Fixed boulders: (stem, radius_xy_m, height_z_m, seed)
BOULDERS = [
    ("rock_1", 0.15, 0.22, 101),  # 30 cm diameter ("30cm rock" on diagram)
    ("rock_2", 0.17, 0.26, 102),  # 34 cm diameter
    ("rock_3", 0.19, 0.30, 103),  # 38 cm diameter
    ("rock_4", 0.18, 0.28, 104),  # 36 cm diameter
    ("rock_5", 0.175, 0.25, 105), # 35 cm diameter
    ("rock_6", 0.16, 0.24, 106),  # 32 cm diameter
    ("rock_7", 0.14, 0.18, 107),  # 28 cm diameter (Excavation Zone)
    ("rock_8", 0.15, 0.20, 108),  # 30 cm diameter (Excavation Zone)
    ("rock_9", 0.13, 0.16, 109),  # 26 cm diameter (Excavation Zone)
]


def _normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    mag = math.sqrt(nx * nx + ny * ny + nz * nz)
    if mag < 1e-12:
        return (0.0, 0.0, 1.0)
    return (nx / mag, ny / mag, nz / mag)


def write_binary_stl(path: str, triangles: List[Tuple[Vec3, Vec3, Vec3]]) -> None:
    header = b"Deterministic Caterpillar Arena Mesh".ljust(80, b"\0")
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(triangles)))
        for a, b, c in triangles:
            n = _normal(a, b, c)
            f.write(struct.pack("<12fH", n[0], n[1], n[2], *a, *b, *c, 0))


def write_obj(
    path: str,
    vertices: List[Vec3],
    uvs: List[Vec2],
    faces: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]],
) -> None:
    vnorms = [[0.0, 0.0, 0.0] for _ in range(len(vertices))]
    for (v1, _), (v2, _), (v3, _) in faces:
        n = _normal(vertices[v1 - 1], vertices[v2 - 1], vertices[v3 - 1])
        for vi in (v1 - 1, v2 - 1, v3 - 1):
            vnorms[vi][0] += n[0]
            vnorms[vi][1] += n[1]
            vnorms[vi][2] += n[2]

    with open(path, "w") as f:
        f.write("# Deterministic UV-mapped mesh with normals\n")
        for vx, vy, vz in vertices:
            f.write(f"v {vx:.5f} {vy:.5f} {vz:.5f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.5f} {v:.5f}\n")
        for nx, ny, nz in vnorms:
            mag = math.sqrt(nx * nx + ny * ny + nz * nz)
            if mag < 1e-12:
                f.write("vn 0.00000 0.00000 1.00000\n")
            else:
                f.write(f"vn {nx / mag:.5f} {ny / mag:.5f} {nz / mag:.5f}\n")
        for (v1, t1), (v2, t2), (v3, t3) in faces:
            f.write(f"f {v1}/{t1}/{v1} {v2}/{t2}/{v2} {v3}/{t3}/{v3}\n")


def sand_height(x: float, y: float) -> float:
    """Deterministic uneven tilled sand elevation at (x, y) with nominal surface at 0.30 m."""
    z = SAND_DEPTH_Z
    if x > 2.0:
        # Smooth ramp-in over 0.30 m from the Starting/Construction boundary
        blend = min(1.0, (x - 2.0) / 0.30)
        uneven = (
            0.018 * math.sin(1.4 * x + 0.6 * y) * math.cos(1.3 * y)
            + 0.010 * math.cos(3.2 * x - 1.1 * y)
            + 0.005 * math.sin(6.5 * x) * math.sin(5.2 * y)
        )
        z += blend * uneven

    for cx, cy, diam, depth, rim in CRATERS:
        r_crater = diam * 0.5
        dist = math.hypot(x - cx, y - cy)
        if dist < r_crater:
            t = dist / r_crater
            bowl = 0.5 * (1.0 + math.cos(math.pi * t))
            z -= depth * bowl
        elif dist < r_crater * 1.48:
            t = (dist - r_crater) / (r_crater * 0.48)
            z += rim * math.sin(math.pi * t) * 0.55

    return max(0.02, z)


def generate_terrain_meshes(stl_path: str, obj_path: str, vis_step: float = 0.040, col_step: float = 0.080) -> Tuple[int, int]:
    def _build_grid(step: float):
        nx = int(round(ARENA_LENGTH_X / step))
        ny = int(round(ARENA_WIDTH_Y / step))
        dx = ARENA_LENGTH_X / nx
        dy = ARENA_WIDTH_Y / ny

        verts: List[Vec3] = []
        uvs: List[Vec2] = []
        top_idx = [[0] * (ny + 1) for _ in range(nx + 1)]

        for i in range(nx + 1):
            for j in range(ny + 1):
                x = i * dx
                y = j * dy
                z = sand_height(x, y)
                verts.append((x, y, z))
                uvs.append((x / ARENA_LENGTH_X, y / ARENA_WIDTH_Y))
                top_idx[i][j] = len(verts)

        bot_y0, bot_ymax = [], []
        for i in range(nx + 1):
            x = i * dx
            verts.append((x, 0.0, 0.0))
            uvs.append((x / ARENA_LENGTH_X, 0.0))
            bot_y0.append(len(verts))
            verts.append((x, ARENA_WIDTH_Y, 0.0))
            uvs.append((x / ARENA_LENGTH_X, 1.0))
            bot_ymax.append(len(verts))

        bot_x0, bot_xmax = [], []
        for j in range(ny + 1):
            y = j * dy
            verts.append((0.0, y, 0.0))
            uvs.append((0.0, y / ARENA_WIDTH_Y))
            bot_x0.append(len(verts))
            verts.append((ARENA_LENGTH_X, y, 0.0))
            uvs.append((1.0, y / ARENA_WIDTH_Y))
            bot_xmax.append(len(verts))

        obj_faces: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]] = []
        stl_tris: List[Tuple[Vec3, Vec3, Vec3]] = []

        def add_tri(i1: int, i2: int, i3: int) -> None:
            obj_faces.append(((i1, i1), (i2, i2), (i3, i3)))
            stl_tris.append((verts[i1 - 1], verts[i2 - 1], verts[i3 - 1]))

        for i in range(nx):
            for j in range(ny):
                p00, p10 = top_idx[i][j], top_idx[i + 1][j]
                p11, p01 = top_idx[i + 1][j + 1], top_idx[i][j + 1]
                add_tri(p00, p10, p11)
                add_tri(p00, p11, p01)

        for i in range(nx):
            add_tri(bot_y0[i], bot_y0[i + 1], top_idx[i + 1][0])
            add_tri(bot_y0[i], top_idx[i + 1][0], top_idx[i][0])
            add_tri(bot_ymax[i + 1], bot_ymax[i], top_idx[i][ny])
            add_tri(bot_ymax[i + 1], top_idx[i][ny], top_idx[i + 1][ny])

        for j in range(ny):
            add_tri(bot_x0[j + 1], bot_x0[j], top_idx[0][j])
            add_tri(bot_x0[j + 1], top_idx[0][j], top_idx[0][j + 1])
            add_tri(bot_xmax[j], bot_xmax[j + 1], top_idx[nx][j + 1])
            add_tri(bot_xmax[j], top_idx[nx][j + 1], top_idx[nx][j])

        return verts, uvs, obj_faces, stl_tris

    v_verts, v_uvs, v_faces, _ = _build_grid(vis_step)
    write_obj(obj_path, v_verts, v_uvs, v_faces)
    _, _, _, c_tris = _build_grid(col_step)
    write_binary_stl(stl_path, c_tris)
    return len(v_faces), len(c_tris)


def _icosphere(subdivisions: int) -> Tuple[List[Vec3], List[Tuple[int, int, int]]]:
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts: List[Vec3] = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    verts = [
        (x / math.sqrt(x * x + y * y + z * z),
         y / math.sqrt(x * x + y * y + z * z),
         z / math.sqrt(x * x + y * y + z * z))
        for x, y, z in verts
    ]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]

    cache: Dict[Tuple[int, int], int] = {}

    def midpoint(i1: int, i2: int) -> int:
        key = (min(i1, i2), max(i1, i2))
        if key in cache:
            return cache[key]
        p1, p2 = verts[i1], verts[i2]
        mx, my, mz = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5, (p1[2] + p2[2]) * 0.5
        mag = math.sqrt(mx * mx + my * my + mz * mz)
        verts.append((mx / mag, my / mag, mz / mag))
        idx = len(verts) - 1
        cache[key] = idx
        return idx

    for _ in range(subdivisions):
        new_faces = []
        for a, b, c in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces

    return verts, faces


def generate_rock_meshes(
    stl_path: str, obj_path: str, radius_xy: float, height_z: float, seed: int
) -> Tuple[int, int]:
    """High-detail geological icosphere rock (subdiv=3 for visual, subdiv=2 for collision)."""
    rng = random.Random(seed)
    # Random angular plane waves for sharp realistic rock facets
    planes = [
        (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(2.5, 5.5), rng.uniform(0, 6.28))
        for _ in range(7)
    ]

    def displace_sphere(unit_verts: List[Vec3]) -> Tuple[List[Vec3], List[Vec2]]:
        out_v: List[Vec3] = []
        out_uv: List[Vec2] = []
        for ux, uy, uz in unit_verts:
            ridge = 0.0
            for ax, ay, az, freq, phase in planes:
                ridge += 0.08 * math.cos(freq * (ax * ux + ay * uy + az * uz) + phase)
            # Flatten bottom slightly and taper upper facets
            scale_r = 1.0 + ridge
            px = ux * radius_xy * scale_r
            py = uy * radius_xy * scale_r
            pz = (uz * 0.55 + 0.45) * height_z * (0.95 + 0.5 * ridge)
            pz = max(0.0, pz)
            out_v.append((px, py, pz))
            u = 0.5 + 0.45 * ux
            v = 0.5 + 0.45 * uy
            out_uv.append((u, v))
        return out_v, out_uv

    # Visual OBJ (subdiv=3 -> 1,280 triangles)
    v_unit, f_vis = _icosphere(3)
    vis_verts, vis_uvs = displace_sphere(v_unit)
    obj_faces = [((a + 1, a + 1), (b + 1, b + 1), (c + 1, c + 1)) for a, b, c in f_vis]
    write_obj(obj_path, vis_verts, vis_uvs, obj_faces)

    # Collision STL (subdiv=2 -> 320 triangles)
    c_unit, f_col = _icosphere(2)
    col_verts, _ = displace_sphere(c_unit)
    stl_tris = [(col_verts[a], col_verts[b], col_verts[c]) for a, b, c in f_col]
    write_binary_stl(stl_path, stl_tris)
    return len(obj_faces), len(stl_tris)


def generate_cage_wheel_obj(obj_path: str, radius: float = 0.100, width: float = 0.060) -> int:
    """Create a detailed 4WD cage wheel mesh matching CageWheel_Sprocket_50T_D200 + Transverse_Rod_D6_L60."""
    verts: List[Vec3] = []
    uvs: List[Vec2] = []
    faces: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]] = []

    def add_cylinder(cx: float, cy: float, cz: float, r: float, length_y: float, segs: int, u_val: float) -> None:
        base = len(verts) + 1
        y0, y1 = cy - length_y * 0.5, cy + length_y * 0.5
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            x = cx + r * math.cos(ang)
            z = cz + r * math.sin(ang)
            verts.append((x, y0, z))
            uvs.append((u_val, s / segs))
            verts.append((x, y1, z))
            uvs.append((u_val, s / segs))
        verts.append((cx, y0, cz))
        uvs.append((u_val, 0.5))
        c0 = len(verts)
        verts.append((cx, y1, cz))
        uvs.append((u_val, 0.5))
        c1 = len(verts)

        for s in range(segs):
            s_next = (s + 1) % segs
            a0 = base + 2 * s
            a1 = a0 + 1
            b0 = base + 2 * s_next
            b1 = b0 + 1
            faces.append(((a0, a0), (b0, b0), (b1, b1)))
            faces.append(((a0, a0), (b1, b1), (a1, a1)))
            faces.append(((c0, c0), (b0, b0), (a0, a0)))
            faces.append(((c1, c1), (a1, a1), (b1, b1)))

    # Left & right sprocket rings (radius=0.097m, 5mm thick)
    add_cylinder(0.0, -width * 0.44, 0.0, radius * 0.97, 0.005, 28, 0.2)
    add_cylinder(0.0,  width * 0.44, 0.0, radius * 0.97, 0.005, 28, 0.2)
    # Central hub sleeve (D35 x L60)
    add_cylinder(0.0, 0.0, 0.0, 0.022, width, 18, 0.5)
    # 18 transverse grip rods around outer perimeter (Transverse_Rod_D6_L60)
    n_rods = 18
    for i in range(n_rods):
        ang = 2.0 * math.pi * i / n_rods
        rx = (radius - 0.003) * math.cos(ang)
        rz = (radius - 0.003) * math.sin(ang)
        add_cylinder(rx, 0.0, rz, 0.004, width, 8, 0.8)

    write_obj(obj_path, verts, uvs, faces)
    return len(faces)


def height_to_normal_png(height_map: np.ndarray, strength: float, out_path: str) -> None:
    """Convert a 2D float height field to an RGB tangent-space normal map PNG."""
    gy, gx = np.gradient(height_map)
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(height_map)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    r = ((nx / norm) * 0.5 + 0.5) * 255.0
    g = ((ny / norm) * 0.5 + 0.5) * 255.0
    b = ((nz / norm) * 0.5 + 0.5) * 255.0
    rgb = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(out_path)


def generate_sand_pbr_textures(tex_dir: str) -> None:
    """Create high-res albedo, normal, and roughness maps for the 9m x 5m tilled sand bed."""
    W, H = 2240, 1248  # divisible by 4 (~250 px/m)
    rng = np.random.default_rng(42)

    xs = np.linspace(0.0, ARENA_LENGTH_X, W, dtype=np.float32)[None, :]
    ys = np.linspace(ARENA_WIDTH_Y, 0.0, H, dtype=np.float32)[:, None]

    # Multi-scale sand ripples + micro-tillage + fine grain
    ripple_field = (
        0.50 * np.sin(18.0 * xs + 1.8 * np.sin(2.4 * ys))
        + 0.30 * np.cos(11.0 * ys + 1.2 * xs)
        + 0.15 * np.sin(42.0 * xs + 6.0 * ys)
    )
    grain_fine = rng.normal(0.0, 1.0, size=(H, W)).astype(np.float32)
    grain_coarse = rng.normal(0.0, 1.0, size=(H // 4, W // 4)).astype(np.float32)
    grain_coarse = np.repeat(np.repeat(grain_coarse, 4, axis=0), 4, axis=1)[:H, :W]

    height_detail = ripple_field * 0.7 + grain_fine * 0.35 + grain_coarse * 0.5

    # Warm natural golden-amber dry sand
    r = 216.0 + 11.0 * ripple_field + 9.0 * grain_fine + 8.0 * grain_coarse
    g = 176.0 + 9.5 * ripple_field + 7.5 * grain_fine + 6.5 * grain_coarse
    b = 120.0 + 7.0 * ripple_field + 5.5 * grain_fine + 5.0 * grain_coarse

    # Crater shading & height normal integration
    for cx, cy, diam, depth, _ in CRATERS:
        rad = diam * 0.5
        dist = np.hypot(xs - cx, ys - cy)
        in_bowl = dist < rad
        t = np.clip(dist / rad, 0.0, 1.0)
        shade = 0.5 * (1.0 + np.cos(np.pi * t))
        r = np.where(in_bowl, r - 66.0 * shade, r)
        g = np.where(in_bowl, g - 63.0 * shade, g)
        b = np.where(in_bowl, b - 48.0 * shade, b)
        height_detail = np.where(in_bowl, height_detail - 3.5 * shade, height_detail)

        in_rim = (dist >= rad) & (dist < rad * 1.44)
        rt = np.clip((dist - rad) / (rad * 0.44), 0.0, 1.0)
        rim_boost = np.sin(np.pi * rt)
        r = np.where(in_rim, r + 20.0 * rim_boost, r)
        g = np.where(in_rim, g + 17.0 * rim_boost, g)
        b = np.where(in_rim, b + 12.0 * rim_boost, b)
        height_detail = np.where(in_rim, height_detail + 1.0 * rim_boost, height_detail)

    # Competition Zone Color Tints
    start_mask = (xs <= 2.0) & (ys >= 1.5)
    r = np.where(start_mask, r * 0.76 + 75.0 * 0.24, r)
    g = np.where(start_mask, g * 0.76 + 195.0 * 0.24, g)
    b = np.where(start_mask, b * 0.76 + 85.0 * 0.24, b)

    const_mask = (xs <= 2.0) & (ys < 1.5)
    r = np.where(const_mask, r * 0.76 + 70.0 * 0.24, r)
    g = np.where(const_mask, g * 0.76 + 140.0 * 0.24, g)
    b = np.where(const_mask, b * 0.76 + 215.0 * 0.24, b)

    exc_mask = xs >= 7.5
    r = np.where(exc_mask, r * 0.77 + 228.0 * 0.23, r)
    g = np.where(exc_mask, g * 0.77 + 108.0 * 0.23, g)
    b = np.where(exc_mask, b * 0.77 + 150.0 * 0.23, b)

    rgb = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)

    def px(x_m: float, y_m: float) -> Tuple[int, int]:
        return (int(round(x_m / ARENA_LENGTH_X * (W - 1))), int(round((1.0 - y_m / ARENA_WIDTH_Y) * (H - 1))))

    # Painted zone lines
    draw.line([px(2.0, 0.0), px(2.0, 5.0)], fill=(32, 36, 40), width=8)
    draw.line([px(0.0, 1.5), px(2.0, 1.5)], fill=(32, 36, 40), width=8)
    for seg_y in np.arange(0.05, 4.95, 0.25):
        draw.line([px(7.5, float(seg_y)), px(7.5, float(min(5.0, seg_y + 0.14)))], fill=(195, 48, 110), width=8)

    # Target Berm rectangle + inner Oval Zone (1.25 m x 0.90 m centered at X=1.00, Y=0.75)
    bx0, by0 = px(0.375, 1.20)
    bx1, by1 = px(1.625, 0.30)
    draw.rectangle([bx0, by0, bx1, by1], outline=(225, 35, 35), width=8)
    draw.ellipse([bx0 + 6, by0 + 6, bx1 - 6, by1 - 6], outline=(18, 145, 135), width=10)
    cx_p, cy_p = px(1.00, 0.75)
    draw.ellipse([cx_p - 26, cy_p - 26, cx_p + 26, cy_p + 26], outline=(18, 140, 135), width=6)
    draw.line([(cx_p - 18, cy_p - 18), (cx_p + 18, cy_p + 18)], fill=(18, 140, 135), width=5)
    draw.line([(cx_p - 18, cy_p + 18), (cx_p + 18, cy_p - 18)], fill=(18, 140, 135), width=5)

    img.save(os.path.join(tex_dir, "sand_albedo.png"))

    # Normal map & roughness map
    height_to_normal_png(height_detail, 2.2, os.path.join(tex_dir, "sand_normal.png"))
    rough = np.clip(225.0 + 18.0 * grain_fine, 195, 250).astype(np.uint8)
    Image.fromarray(rough, mode="L").save(os.path.join(tex_dir, "sand_roughness.png"))


def generate_rock_pbr_textures(tex_dir: str) -> None:
    size = 512
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size

    specs = [
        ("rock_rust.png", (164, 92, 58), (206, 138, 96), 11),
        ("rock_ochre.png", (180, 144, 90), (124, 92, 56), 22),
        ("rock_basalt.png", (104, 84, 70), (162, 118, 84), 33),
    ]
    for fname, base_rgb, vein_rgb, seed in specs:
        rng = np.random.default_rng(seed)
        strata = 0.5 + 0.5 * np.sin(20.0 * yy + 3.5 * np.sin(9.0 * xx) + rng.uniform(0, 6))
        speckle = rng.normal(0.0, 20.0, size=(size, size)).astype(np.float32)
        vein_mask = np.clip((strata - 0.62) * 2.8, 0.0, 1.0)
        channels = [
            np.clip(base_rgb[c] * (1.0 - vein_mask) + vein_rgb[c] * vein_mask + speckle, 0, 255)
            for c in range(3)
        ]
        Image.fromarray(np.stack(channels, axis=-1).astype(np.uint8), mode="RGB").save(os.path.join(tex_dir, fname))

    # Shared crisp rock normal & roughness maps
    rng_n = np.random.default_rng(77)
    rock_h = (
        1.5 * np.sin(24.0 * xx) * np.cos(18.0 * yy)
        + 0.8 * np.sin(55.0 * yy + 20.0 * xx)
        + 0.6 * rng_n.normal(0.0, 1.0, size=(size, size)).astype(np.float32)
    )
    height_to_normal_png(rock_h, 2.8, os.path.join(tex_dir, "rock_normal.png"))
    rough = np.clip(230.0 + 15.0 * rng_n.normal(0.0, 1.0, size=(size, size)), 200, 255).astype(np.uint8)
    Image.fromarray(rough, mode="L").save(os.path.join(tex_dir, "rock_roughness.png"))


def generate_wood_and_prop_textures(tex_dir: str) -> None:
    # Plywood / timber wall texture + normal map
    size = 512
    rng = np.random.default_rng(91)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    grain = np.sin(90.0 * yy + 4.0 * np.sin(8.0 * xx)) * 12.0 + rng.normal(0.0, 6.0, (size, size))
    plank_seam = ((yy * 4.0) % 1.0 < 0.02).astype(np.float32) * 35.0
    r = np.clip(174.0 + grain - plank_seam, 0, 255)
    g = np.clip(126.0 + 0.8 * grain - plank_seam, 0, 255)
    b = np.clip(78.0 + 0.6 * grain - plank_seam, 0, 255)
    Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB").save(
        os.path.join(tex_dir, "wood_albedo.png")
    )
    height_to_normal_png((grain - plank_seam) * 0.08, 1.8, os.path.join(tex_dir, "wood_normal.png"))

    # Concrete shop floor texture + normal map
    rng_f = np.random.default_rng(7)
    noise_f = rng_f.normal(0.0, 6.0, size=(size, size)).astype(np.float32)
    base = np.stack(
        [176.0 + noise_f, 184.0 + noise_f, 194.0 + noise_f],
        axis=-1,
    )
    img_f = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")
    draw_f = ImageDraw.Draw(img_f)
    for k in range(0, size, 128):
        draw_f.line([(k, 0), (k, size)], fill=(138, 146, 156), width=3)
        draw_f.line([(0, k), (size, k)], fill=(138, 146, 156), width=3)
    img_f.save(os.path.join(tex_dir, "floor_albedo.png"))
    height_to_normal_png(noise_f * 0.15, 1.5, os.path.join(tex_dir, "floor_normal.png"))

    # CAT yellow & black hazard stripe texture for corner posts / trim
    hz = Image.new("RGB", (256, 256), (242, 188, 12))
    dh = ImageDraw.Draw(hz)
    for x0 in range(-256, 512, 64):
        dh.polygon([(x0, 256), (x0 + 32, 256), (x0 + 288, 0), (x0 + 256, 0)], fill=(28, 30, 34))
    hz.save(os.path.join(tex_dir, "hazard_yellow.png"))

    # 25cm x 25cm ArUco DICT_4X4_50 navigation marker boards (IDs 0..5, Starting Zone perimeter walls only)
    # Valid 4x4 bit pattern surrounded by 1-cell black border + white quiet zone (1 tag per marker per Page 12)
    for marker_id in range(6):
        out_name = f"aruco_marker_{marker_id}.png"
        try:
            import cv2
            aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
            tag = cv2.aruco.drawMarker(aruco_dict, marker_id, 200)
            bordered = cv2.copyMakeBorder(tag, 28, 28, 28, 28, cv2.BORDER_CONSTANT, value=255)
            img_m = Image.fromarray(bordered, mode="L").convert("RGB")
        except Exception:
            img_m = Image.new("RGB", (256, 256), (245, 245, 245))
            dm = ImageDraw.Draw(img_m)
            dm.rectangle([28, 28, 228, 228], fill=(20, 20, 24))
        img_m.save(os.path.join(tex_dir, out_name))
        if marker_id == 0:
            img_m.save(os.path.join(tex_dir, "aruco_marker.png"))


def main() -> None:
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mesh_dir = os.path.join(pkg_root, "models", "caterpillar_arena", "meshes")
    tex_dir = os.path.join(pkg_root, "models", "caterpillar_arena", "materials", "textures")
    rover_mesh_dir = os.path.join(pkg_root, "models", "caterpillar_rover", "meshes")
    os.makedirs(mesh_dir, exist_ok=True)
    os.makedirs(tex_dir, exist_ok=True)
    os.makedirs(rover_mesh_dir, exist_ok=True)

    vis_tris, col_tris = generate_terrain_meshes(
        os.path.join(mesh_dir, "sand_terrain.stl"),
        os.path.join(mesh_dir, "sand_terrain.obj"),
    )
    print(f"Generated terrain meshes (visual={vis_tris} tris, collision={col_tris} tris)")

    for stem, r_xy, h_z, seed in BOULDERS:
        v_tris, c_tris = generate_rock_meshes(
            os.path.join(mesh_dir, f"{stem}.stl"),
            os.path.join(mesh_dir, f"{stem}.obj"),
            r_xy,
            h_z,
            seed,
        )
        print(f"Generated {stem} (visual={v_tris} tris, col={c_tris} tris)")

    wheel_tris = generate_cage_wheel_obj(os.path.join(rover_mesh_dir, "cage_wheel.obj"))
    print(f"Generated rover cage_wheel.obj ({wheel_tris} tris)")

    generate_sand_pbr_textures(tex_dir)
    generate_rock_pbr_textures(tex_dir)
    generate_wood_and_prop_textures(tex_dir)
    print("Generated all PBR albedo, normal, roughness, and prop textures in", tex_dir)


if __name__ == "__main__":
    main()
