"""Read the official C3VD v1 release and rectify its omnidirectional views."""

from pathlib import Path
import re

import cv2
import numpy as np


def grouped_frames(root: Path):
    frames = {}
    for path in root.rglob("*_color.*"):
        match = re.fullmatch(r"(\d+)_color", path.stem)
        if match:
            frame = int(match[1])
            if frame in frames:
                raise ValueError(f"Duplicate C3VD RGB frame {frame} under {root}")
            frames[frame] = path
    if len(frames) < 6:
        raise ValueError(f"Expected an extracted C3VD registered sequence under {root}")
    return frames


def split_frames(frames, count, start, end):
    ordered = sorted(fid for fid in frames if start <= fid <= end)
    if len(ordered) < 6:
        raise ValueError("Select a frame range containing at least six RGB frames")
    sample = [ordered[i] for i in np.linspace(0, len(ordered) - 1, min(count, len(ordered))).round().astype(int)]
    test = sample[2:-1:3]
    train = [fid for fid in sample if fid not in test]
    return train, test


class Rectification:
    def __init__(self, calibration, width, height, focal_ratio):
        ws, hs, cx, cy, a0, a2, a3, a4, c, d, e = np.loadtxt(calibration).ravel()
        self.source_size = (int(ws), int(hs))
        focal = width * focal_ratio
        self.K = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]], np.float32)
        yy, xx = np.indices((height, width), dtype=np.float64)
        x = (xx - self.K[0, 2]) / focal
        y = (yy - self.K[1, 2]) / focal
        norm = np.hypot(x, y)
        # Invert r / z(r) only on its front-facing monotonic branch.
        radii = np.linspace(0, np.hypot(ws, hs), 20000)
        z = a0 + a2 * radii**2 + a3 * radii**3 + a4 * radii**4
        front = np.flatnonzero(z <= 0)
        stop = front[0] if len(front) else len(z)
        radii = radii[:stop]
        ratio = radii / z[:stop]
        if np.any(np.diff(ratio) <= 0):
            raise ValueError("C3VD calibration is not monotonic on the front branch")
        rho = np.interp(norm, ratio, radii, right=np.nan)
        factor = np.divide(rho, norm, out=np.zeros_like(norm), where=norm > 0)
        u, v = x * factor, y * factor
        self.map_x = (cx + c * u + d * v).astype(np.float32)
        self.map_y = (cy + e * u + v).astype(np.float32)
        self.valid = (
            (self.map_x >= 0) & (self.map_x < ws - 1)
            & (self.map_y >= 0) & (self.map_y < hs - 1)
        )

    def remap(self, image, mode):
        if image is None or image.shape[1::-1] != self.source_size:
            raise ValueError(f"Invalid frame or mismatched C3VD calibration, expected {self.source_size}")
        return cv2.remap(image, self.map_x, self.map_y, mode)

    def rgb(self, path):
        image = self.remap(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.INTER_LINEAR)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def depth(self, path):
        encoded = self.remap(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), cv2.INTER_NEAREST)
        if encoded.ndim != 2 or encoded.dtype != np.uint16:
            raise ValueError(f"Expected 16-bit C3VD depth at {path}")
        valid = self.valid & (encoded > 0) & (encoded < 65535)
        return np.where(valid, encoded.astype(np.float32) * (100.0 / 65535.0), 0)


def reference_poses(root, frames):
    paths = list(root.rglob("pose.txt"))
    if len(paths) != 1:
        raise ValueError(f"Expected one C3VD pose.txt, found {len(paths)}")
    rows = []
    for line in paths[0].read_text().splitlines():
        if line.strip():
            rows.append(np.fromstring(line.replace(",", " "), sep=" "))
    poses = np.asarray(rows).reshape(-1, 4, 4)
    homogeneous = [0, 0, 0, 1]
    if not np.allclose(poses[:, 3], homogeneous, atol=1e-4):
        if not np.allclose(poses[:, :, 3], homogeneous, atol=1e-4):
            raise ValueError("C3VD pose.txt does not contain homogeneous camera-to-world matrices")
        poses = poses.transpose(0, 2, 1).copy()
    if min(frames) == 1 and max(frames) == len(poses):
        poses = np.concatenate([np.full((1, 4, 4), np.nan), poses])
    if max(frames) >= len(poses):
        raise ValueError("C3VD RGB frame IDs exceed the pose log")
    return poses


def ground_truth(root, frames, rect, test_ids):
    poses = reference_poses(root, frames)
    depth_paths = {}
    for path in root.rglob("*_depth.*"):
        match = re.fullmatch(r"(\d+)_depth", path.stem)
        if match and int(match[1]) in test_ids:
            fid = int(match[1])
            if fid in depth_paths:
                raise ValueError(f"Duplicate C3VD depth frame {fid} under {root}")
            depth_paths[fid] = path
    if len(depth_paths) != len(test_ids):
        raise ValueError(f"Missing C3VD depth frames: {sorted(set(test_ids) - depth_paths.keys())}")
    depth = [rect.depth(depth_paths[fid]) for fid in test_ids]
    mesh_paths = list(root.rglob("coverage_mesh.obj"))
    if len(mesh_paths) != 1:
        raise ValueError("Expected one C3VD coverage_mesh.obj")
    return poses, np.stack(depth), mesh_paths[0]


def observed_mesh(path):
    """C3VD associates UV index 1 with faces observed somewhere in the capture."""
    vertices, faces = [], []
    for line in path.open(encoding="utf-8"):
        fields = line.split()
        if fields and fields[0] == "v":
            vertices.append([float(value) for value in fields[1:4]])
        if fields and fields[0] == "f":
            face = [value.split("/") for value in fields[1:]]
            if len(face) == 3 and all(len(value) > 1 and value[1] == "1" for value in face):
                faces.append([int(value[0]) - 1 for value in face])
    if not faces:
        raise ValueError(f"No observed reference faces (UV index 1) in {path}")
    return np.asarray(vertices, np.float32), np.asarray(faces, np.int32)
