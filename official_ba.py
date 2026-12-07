"""Run the VGGT demo's VGGSfM tracker and PyCOLMAP BA on calibrated RGB."""

import random

import cv2
import numpy as np

from geometry import backproject, sample


def refine_official_poses(rgb, valid, K, poses, depth, confidence):
    import pycolmap
    import torch
    from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap, pycolmap_to_batch_np_matrix
    from vggt.dependency.track_predict import predict_tracks

    np.random.seed(42)
    random.seed(42)
    torch.manual_seed(42)
    # The upstream tracker requires square images. Use the original seed
    # predictions and move pixels and calibrated rays into the same square.
    side = 512
    height, width = rgb.shape[1:3]
    scale = side / max(height, width)
    affine = np.array([
        [scale, 0, (side - scale * width + scale - 1) / 2],
        [0, scale, (side - scale * height + scale - 1) / 2],
        [0, 0, 1],
    ])
    square_K = affine @ K

    def square(frames, interpolation):
        return np.stack([cv2.warpAffine(frame, affine[:2], (side, side), flags=interpolation) for frame in frames])

    image = square(rgb, cv2.INTER_LINEAR)
    mask = square(valid.astype(np.uint8), cv2.INTER_NEAREST) > 0
    z = square(depth, cv2.INTER_NEAREST)
    conf = np.where(mask & (z > 0), square(confidence, cv2.INTER_NEAREST), 0)
    pointmaps = np.stack([backproject(frame, square_K, pose) for frame, pose in zip(z, poses)])
    images = torch.from_numpy(image).cuda().float().permute(0, 3, 1, 2) / 255
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        tracks, visibility, point_conf, points, colors = predict_tracks(
            images, conf=conf, points_3d=pointmaps, max_query_pts=4096,
            query_frame_num=8, keypoint_extractor="aliked+sp", fine_tracking=True,
            max_points_num=6144,
        )

    support = (visibility > 0.2) & (point_conf[None] > 0) & np.isfinite(tracks).all(-1)
    for i in range(len(rgb)):
        support[i] &= sample(mask[i].astype(np.uint8), tracks[i], cv2.INTER_NEAREST) > 0
    w2c = np.linalg.inv(poses)[:, :3]
    intrinsics = np.broadcast_to(square_K, (len(rgb), 3, 3))
    for threshold in (4.0, 8.0, 16.0, 32.0):
        reconstruction, used = batch_np_matrix_to_pycolmap(
            points, w2c, intrinsics, tracks, np.array([side, side]), masks=support,
            max_reproj_error=threshold, shared_camera=True, camera_type="PINHOLE", points_rgb=colors,
        )
        if reconstruction is not None and reconstruction.num_reg_images() == len(rgb):
            break
    else:
        raise ValueError("Official VGGT BA cannot register every training frame")
    options = pycolmap.BundleAdjustmentOptions()
    options.refine_focal_length = False
    options.refine_principal_point = False
    options.refine_extra_params = False
    pycolmap.bundle_adjustment(reconstruction, options)
    _, optimized, _, _ = pycolmap_to_batch_np_matrix(reconstruction, camera_type="PINHOLE")
    new_w2c = np.broadcast_to(np.eye(4), (len(rgb), 4, 4)).copy()
    new_w2c[:, :3] = optimized
    new_poses = np.linalg.inv(new_w2c)

    # BA scale is arbitrary. Express the adjusted translations in the same
    # units as the untouched VGGT dense depths using paired sparse depths.
    ratios = []
    used_points = points[used]
    for pid, point in reconstruction.points3D.items():
        original = used_points[pid - 1]
        for observation in point.track.elements:
            i = observation.image_id - 1
            old_z = w2c[i, 2, :3] @ original + w2c[i, 2, 3]
            new_z = new_w2c[i, 2, :3] @ point.xyz + new_w2c[i, 2, 3]
            if old_z > 0 and new_z > 0:
                ratios.append(old_z / new_z)
    if not ratios or not np.isfinite(new_poses).all():
        raise ValueError("Official VGGT BA did not produce a finite scale and trajectory")
    gauge = float(np.median(ratios))
    new_poses = np.linalg.inv(new_poses[0]) @ new_poses
    new_poses[:, :3, 3] *= gauge
    new_poses = poses[0] @ new_poses
    return new_poses.astype(np.float32), {
        "implementation": "VGGT demo VGGSfM tracks and PyCOLMAP BA with fixed calibrated intrinsics",
        "tracker_image_size": side, "tracks": int(used.sum()),
        "initial_reprojection_threshold_px": threshold,
        "ba_to_raw_depth_scale": gauge,
    }
