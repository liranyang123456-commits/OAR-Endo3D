"""Pinhole transforms, depth fusion, and geometry scoring."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def grid_rays(K, shape):
    y, x = np.indices(shape, dtype=np.float32)
    pixels = np.stack([x, y, np.ones_like(x)], axis=-1)
    return (pixels @ np.linalg.inv(K).T).astype(np.float32)


def backproject(depth, K, c2w):
    camera = grid_rays(K, depth.shape) * depth[..., None]
    return camera @ c2w[:3, :3].T + c2w[:3, 3]


def project(points, K, c2w):
    xyz = (points - c2w[:3, 3]) @ c2w[:3, :3]
    xy = xyz @ K.T
    z = xyz[..., 2]
    return xy[..., :2] / np.maximum(z[..., None], 1e-9), z


def sample(array, xy, mode=cv2.INTER_LINEAR):
    # OpenCV's remap has a signed-16-bit axis-size limit.
    original_shape = xy.shape[:-1]
    if len(original_shape) == 2:
        xy = np.nan_to_num(xy.astype(np.float32), nan=-1, posinf=-1, neginf=-1)
        return cv2.remap(array, xy[..., 0], xy[..., 1], mode)
    result = [sample(array, part[:, None, :], mode)[:, 0] for part in np.array_split(xy, max(1, int(np.ceil(len(xy) / 16000)))) if len(part)]
    return np.concatenate(result) if result else np.empty(0, np.float32)


def visible(points, K, poses, depths, tolerance):
    covered = np.zeros(points.shape[:-1], dtype=bool)
    for pose, depth in zip(poses, depths):
        xy, z = project(points, K, pose)
        image_z = sample(depth, xy, cv2.INTER_NEAREST)
        covered |= (z > 0) & (image_z > 0) & (np.abs(image_z - z) <= tolerance)
    return covered


def align_poses(estimated, reference, scale_anchor=None):
    """One orientation-assisted Sim(3), optionally anchored by training depth."""
    rel = reference[:, :3, :3] @ estimated[:, :3, :3].transpose(0, 2, 1)
    rotation = Rotation.from_matrix(rel).mean().as_matrix()
    src = estimated[:, :3, 3] @ rotation.T
    dst = reference[:, :3, 3]
    a, b = src - src.mean(0), dst - dst.mean(0)
    denominator = np.sum(a * a)
    scale = np.sum(a * b) / max(denominator, 1e-12) if scale_anchor is None else scale_anchor
    if not np.isfinite(scale) or scale <= 0 or (scale_anchor is None and denominator < 1e-10):
        raise ValueError("Training cameras could not determine a positive evaluation scale")
    translation = dst.mean(0) - scale * src.mean(0)
    ate = np.sqrt(np.mean(np.sum((scale * src + translation - dst)**2, axis=-1)))
    return float(scale), rotation, translation, float(ate)


def anchor_depth_scale(predicted, reference):
    ratios = []
    for estimate, truth in zip(predicted, reference):
        valid = (estimate > 0) & (truth > 0) & np.isfinite(estimate) & np.isfinite(truth)
        if valid.sum() >= 100:
            ratios.append(float(np.median(truth[valid] / estimate[valid])))
    if len(ratios) < 3:
        raise ValueError("Need at least three reference depth maps to anchor evaluation scale")
    return float(np.median(ratios))


def fusion_grid(K, views, voxel):
    samples = []
    for _, depth, c2w in views:
        points = backproject(depth, K, c2w)[::4, ::4]
        samples.append(points[depth[::4, ::4] > 0])
    if not any(len(view) for view in samples):
        raise ValueError("No supported depth samples for the fusion grid")
    lower, upper = np.quantile(np.concatenate(samples), [0.005, 0.995], axis=0)
    lower = (np.floor(lower / voxel) - 8) * voxel
    dims = tuple(np.ceil((upper - lower) / voxel).astype(int) + 9)
    if np.prod(dims) > 15_000_000:
        raise ValueError(f"TSDF grid {dims} is too large. Increase --voxel-ratio or shorten the window.")
    return lower.astype(np.float32), dims


def fuse(K, views, grid, voxel, depth_limit):
    import open3d as o3d
    from scipy.ndimage import binary_erosion
    from skimage.measure import marching_cubes

    lower, dims = grid
    size = int(np.prod(dims))
    field = np.ones(size, dtype=np.float32)
    weights = np.zeros(size, dtype=np.uint16)
    trunc = 4 * voxel
    for first in range(0, size, 125000):
        last = min(first + 125000, size)
        ijk = np.column_stack(np.unravel_index(np.arange(first, last), dims)).astype(np.float32)
        xyz = lower + ijk * voxel
        total = np.zeros(last - first, np.float32)
        count = weights[first:last]
        for _, depth, camera in views:
            uv, z = project(xyz, K, camera)
            depth_at_uv = sample(depth, uv, cv2.INTER_NEAREST)
            sdf = depth_at_uv - z
            valid = (z > 0) & (depth_at_uv > 0) & (depth_at_uv < depth_limit) & (sdf >= -trunc)
            total += np.where(valid, np.minimum(sdf / trunc, 1), 0).astype(np.float32)
            count += valid
        np.divide(total, count, out=field[first:last], where=count > 0)

    # Keep zero crossings away from the unobserved boundaries of the volume.
    supported = binary_erosion(weights.reshape(dims) > 0, structure=np.ones((3, 3, 3), dtype=bool))
    surface = field.reshape(dims)
    if not supported.any() or np.min(surface[supported]) >= 0:
        raise ValueError("TSDF produced no surface. Check alpha coverage, voxel size, and depths.")
    vertices, faces, _, _ = marching_cubes(surface, 0, spacing=(voxel,) * 3, mask=supported, allow_degenerate=False)
    vertices += lower
    colors = np.zeros_like(vertices, dtype=np.float32)
    votes = np.zeros(len(vertices), np.float32)
    for image, depth, camera in views:
        uv, z = project(vertices, K, camera)
        measured = sample(depth, uv, cv2.INTER_NEAREST)
        seen = (z > 0) & (measured > 0) & (np.abs(measured - z) < trunc)
        colors += np.where(seen[:, None], sample(image, uv), 0)
        votes += seen
    colors = np.divide(colors, votes[:, None], out=np.full_like(colors, 0.5), where=votes[:, None] > 0)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    mesh.compute_vertex_normals()
    return mesh


def raycaster(mesh):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def raycast_depth(scene, K, c2w, shape):
    import open3d as o3d

    xyz = grid_rays(K, shape) @ c2w[:3, :3].T
    origins = np.broadcast_to(c2w[:3, 3], xyz.shape)
    rays = o3d.core.Tensor(np.concatenate([origins, xyz], axis=-1).astype(np.float32))
    hit = scene.cast_rays(rays)["t_hit"].numpy()
    return np.where(np.isfinite(hit), hit, 0)


def depth_metrics(pred, target, mask):
    valid = mask & (target > 0)
    compared = valid & (pred > 0)
    count = int(compared.sum())
    error = (pred - target)[compared]
    return {
        "coverage": float(count / max(1, int(valid.sum()))),
        "pixels": count,
        "mae_mm": float(np.abs(error).mean()) if count else None,
        "rmse_mm": float(np.sqrt(np.mean(error**2))) if count else None,
        "absrel": float(np.mean(np.abs(error) / target[compared])) if count else None,
    }
