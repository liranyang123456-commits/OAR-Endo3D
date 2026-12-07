"""Export persistent tissue points from the original EndoEgoSim mesh and deformation."""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


def raycaster(vertices, faces, pose):
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    facing = np.sum(normals * (triangles[:, 0] - pose[:3, 3]), axis=-1) < 0
    face_ids = np.flatnonzero(facing)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices, o3d.core.Dtype.Float32),
                        o3d.core.Tensor(faces[face_ids], o3d.core.Dtype.UInt32))
    return scene, face_ids


def windows_path(path):
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", path)
    if sys.platform.startswith("linux") and match:
        return "/mnt/" + match[1].lower() + "/" + match[2].replace("\\", "/")
    return path


def load_archive(sequence, frame, name):
    path = sequence / name / f"{frame:06d}.png"
    result = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if result is None:
        raise FileNotFoundError(path)
    return result


def track_material(sequence, start, count, near, cam, poses, vertices, faces, deform):
    intr = json.loads((sequence / "intrinsics.json").read_text())
    K = np.asarray(intr["K"])
    if not np.allclose(K, [[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]], atol=1e-7):
        raise ValueError("Replayed and archived intrinsics disagree")
    ref_poses = np.loadtxt(sequence / "pose_c2w.txt").reshape(-1, 4, 4)
    if len(ref_poses) != len(poses):
        raise ValueError("Replayed and archived sequence lengths disagree")
    pose_difference = float(np.abs(np.linalg.inv(poses[0]) @ poses - ref_poses).max())
    if pose_difference > 1e-6:
        raise ValueError(f"Replayed camera trajectory differs from archive (max delta {pose_difference:.6g})")
    times = np.arange(start, start + count)
    if start < 0 or times[-1] >= len(poses):
        raise ValueError("Replay extends outside archive")
    # One ray per RGB model pixel, through the archived full-resolution pixel center.
    rows, cols = np.mgrid[:cam.height:2, :cam.width:2]
    pixels = np.c_[cols.ravel() + 0.5, rows.ravel() + 0.5, np.ones(rows.size)]
    rays = pixels @ np.linalg.inv(K).T
    origin = np.broadcast_to(poses[start, :3, 3], rays.shape)
    directions = rays @ poses[start, :3, :3].T
    primary = np.c_[origin + near * directions, directions].astype(np.float32)
    initial_scene, initial_faces = raycaster(vertices + deform(start), faces, poses[start])
    initial = initial_scene.cast_rays(o3d.core.Tensor(primary))
    tri = initial["primitive_ids"].numpy()
    reference_mask = load_archive(sequence, start, "object_mask")[::2, ::2].ravel()
    initial_depth = load_archive(sequence, start, "depth")[::2, ::2].ravel()
    depth0 = initial["t_hit"].numpy() + near
    keep = (reference_mask == 1) & (initial_depth > 0) & np.isfinite(depth0) & (abs(depth0 - initial_depth) <= 1)
    y, x = rows.ravel()[keep] // 2, cols.ravel()[keep] // 2
    tri = initial_faces[tri[keep]]
    weights = initial["primitive_uvs"].numpy()[keep]
    weights = np.c_[1 - weights.sum(-1), weights]
    topology = faces[tri]
    points, visibility, parallax, audits, positions = [], [], [], [], []
    transform = np.linalg.inv(poses[start])
    for frame in times:
        pose = poses[frame]
        vertices_t = vertices + deform(int(frame))
        scene, _ = raycaster(vertices_t, faces, pose)
        xyz = (vertices_t[topology] * weights[..., None]).sum(1)
        xyz_ref = xyz @ transform[:3, :3].T + transform[:3, 3]
        camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
        uv = (camera @ K.T)[:, :2] / camera[:, 2:3]
        col, row = np.floor(uv).astype(int).T
        z = load_archive(sequence, frame, "depth")
        objects = load_archive(sequence, frame, "object_mask")
        ix = np.clip(col, 0, cam.width - 1)
        iy = np.clip(row, 0, cam.height - 1)
        valid = ((col >= 0) & (col < cam.width) & (row >= 0) & (row < cam.height)
                 & (camera[:, 2] > 0) & (objects[iy, ix] == 1) & (z[iy, ix] > 0)
                 & (abs(camera[:, 2] - z[iy, ix]) <= 1.5))
        # Verify archived tissue against replay at the same pixel centers, independently of the tracked points.
        directions = rays @ pose[:3, :3].T
        check = np.c_[pose[:3, 3] + near * directions, directions]
        hit = scene.cast_rays(o3d.core.Tensor(check.astype(np.float32)))["t_hit"].numpy() + near
        archive_z, archive_mask = z[::2, ::2].ravel(), objects[::2, ::2].ravel()
        compare = (archive_mask == 1) & (archive_z > 0)
        fraction = float((np.isfinite(hit[compare]) & (np.abs(hit[compare] - archive_z[compare]) <= 1)).mean()) if compare.any() else np.nan
        if compare.any() and fraction < 0.97:
            raise ValueError(f"Frame {frame}: only {fraction:.1%} of tissue rays agree with archived depth within 1 mm")
        audits.append(fraction)
        positions.append(uv.astype(np.float32) / 2)
        points.append(xyz_ref.astype(np.float32))
        visibility.append(valid)
        # Camera-only angular baseline, evaluated at the same reference material point.
        ref_world = points[0] @ poses[start, :3, :3].T + poses[start, :3, 3]
        first, other = ref_world - origin[0], ref_world - pose[:3, 3]
        cosine = (first * other).sum(-1) / (np.linalg.norm(first, axis=-1) * np.linalg.norm(other, axis=-1))
        parallax.append(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))).astype(np.float32))
    return dict(frames=times, reference_xy=np.c_[x, y], triangle_id=tri, vertex_id=topology, barycentric=weights,
                xyz_mm=np.stack(points), displacement_mm=np.stack(points) - points[0], projected_xy=np.stack(positions),
                visible=np.stack(visibility), parallax_deg=np.stack(parallax), replay_depth_agreement=np.array(audits),
                camera_max_abs_difference=pose_difference, reference_shape=rows.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("egolite_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sequences", type=Path, nargs="+")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--window", type=int, default=26)
    args = parser.parse_args()
    if args.window < 2:
        parser.error("Window must contain at least two frames")
    cv2.setNumThreads(2)
    sys.path.insert(0, str(args.egolite_root))
    from endosim.config import GenConfig
    from endosim.dataset.generator import generate_sequence
    from endosim.scene import objects, organ, texture
    for name in ("CHOLEC_IMG", "CHOLEC_MASK", "SCARED_COLOR", "MIS_ROOT", "HYPERKVASIR_IMG"):
        setattr(texture, name, windows_path(getattr(texture, name)))
    objects.BOP_MODELS_DIR = windows_path(objects.BOP_MODELS_DIR)
    organ.ORGAN_MESHES = {name: (windows_path(mesh), windows_path(pose) if pose else None)
                         for name, (mesh, pose) in organ.ORGAN_MESHES.items()}
    bank = texture.build_bank(train_frac=0.7, seed=0)
    args.output.mkdir(parents=True, exist_ok=True)
    for seq in args.sequences:
        meta = json.loads((seq / "meta.json").read_text())
        if meta["appearance"]["barrel_k1"] != 0:
            raise ValueError("Persistent pinhole rays require an undistorted archive")
        cfg = GenConfig.from_dict(meta["config"])
        output = args.output / f"{seq.name}.npz"
        if output.exists():
            continue

        def export(cam, poses, vertices, faces, deform):
            data = track_material(seq, args.start, args.window, cfg.near_mm, cam, poses, vertices, faces, deform)
            staged = output.with_suffix(".tmp.npz")
            np.savez_compressed(staged, **data)
            staged.replace(output)
            print(seq.name, len(data["triangle_id"]), f"depth agreement min {np.nanmin(data['replay_depth_agreement']):.3f}",
                  flush=True)

        generate_sequence(seq.name, meta["seed"], cfg, bank=bank,
                          split="test" if meta["split"] == "test" else "train",
                          meta_split=meta["split"], tissue_replay=export)


if __name__ == "__main__":
    main()
