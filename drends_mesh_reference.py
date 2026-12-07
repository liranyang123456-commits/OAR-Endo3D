"""Secondary reference by rasterizing short native-neighbor DRENDS ToF triangles."""

import json

import cv2
import h5py
from numba import njit
import numpy as np
from scipy.spatial.transform import Rotation

from drends_physical import calibration, ROOT, OUT, SEQUENCES, H, W


@njit
def raster(xyz, uv, ws):
    zbuf = np.full((H, W), np.inf)
    inside = np.zeros((H, W), np.bool_)
    for y in range(xyz.shape[0] - 1):
        for x in range(xyz.shape[1] - 1):
            for flip in range(2):
                if flip == 0:
                    ay, ax, by, bx, cy, cx = y, x, y, x + 1, y + 1, x
                else:
                    ay, ax, by, bx, cy, cx = y + 1, x + 1, y + 1, x, y, x + 1
                a, b, c = xyz[ay, ax], xyz[by, bx], xyz[cy, cx]
                if not (10 < a[2] < 300 and 10 < b[2] < 300 and 10 < c[2] < 300):
                    continue
                if (
                    max(
                        np.sum((a - b) ** 2), np.sum((a - c) ** 2), np.sum((c - b) ** 2)
                    )
                    > 25
                ):
                    continue
                u, v = uv[ay, ax]
                u1, v1 = uv[by, bx]
                u2, v2 = uv[cy, cx]
                if not (np.isfinite(u + u1 + u2 + v + v1 + v2)):
                    continue
                det = (v1 - v2) * (u - u2) + (u2 - u1) * (v - v2)
                if abs(det) < 0.001:
                    continue
                xmin = max(0, int(np.ceil(min(u, u1, u2))))
                xmax = min(W - 1, int(np.floor(max(u, u1, u2))))
                ymin = max(0, int(np.ceil(min(v, v1, v2))))
                ymax = min(H - 1, int(np.floor(max(v, v1, v2))))
                for j in range(ymin, ymax + 1):
                    for i in range(xmin, xmax + 1):
                        w0 = ((v1 - v2) * (i - u2) + (u2 - u1) * (j - v2)) / det
                        w1 = ((v2 - v) * (i - u2) + (u - u2) * (j - v2)) / det
                        w2 = 1.0 - w0 - w1
                        if min(w0, w1, w2) < -1e-7:
                            continue
                        z = 1.0 / (w0 / a[2] + w1 / b[2] + w2 / c[2])
                        if z < zbuf[j, i]:
                            zbuf[j, i] = z
                            inside[j, i] = ws[ay, ax] and ws[by, bx] and ws[cy, cx]
    return np.where(inside, zbuf, 0.0).astype(np.float32)


def mesh_reference(seq, frames):
    p = calibration()
    K = p["left_P"][:, :3].copy()
    K[0] *= W / 1920
    K[1] *= H / 1080
    comp = json.loads((ROOT / "fine_transform.json").read_text())[seq]
    rot = Rotation.from_euler("xyz", p["he_lap_R"], degrees=True).as_matrix()
    fix = Rotation.from_euler("xyz", comp["R"], degrees=True).as_matrix()
    ws = cv2.imread(str(ROOT / "workspace_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    maps = []
    with h5py.File(ROOT / seq / "point_clouds.hdf5") as f:
        for i in frames:
            raw = f["xyz"][i].astype(np.float64)
            ok = np.all(np.isfinite(raw) & (abs(raw) < 2000), axis=2) & (
                raw[:, :, 2] > 0
            )
            raw[~ok] = np.nan
            xyz = (raw @ rot.T + 1000 * p["he_lap_T"]) @ fix - 1000 * np.asarray(
                comp["T"]
            )
            uv = (xyz @ K.T)[:, :, :2] / xyz[:, :, 2, None]
            depth = raster(xyz, uv, ws)
            # Reject the boundary of a surface represented by a neighboring triangle.
            low = cv2.erode(
                np.where(depth > 0, depth, np.float32(1e6)), np.ones((3, 3), np.uint8)
            )
            high = cv2.dilate(depth, np.ones((3, 3), np.uint8))
            maps.append(np.where(high - low < 5, depth, 0))
    return K, np.stack(maps)


if __name__ == "__main__":
    from drends_metrology import ANNOT, score, board

    annotations = json.loads(ANNOT.read_text())
    rows = []
    for seq in SEQUENCES:
        print(seq, flush=True)
        rows.append(score(seq, annotations[seq], reference=mesh_reference))
    (OUT / "mesh_sensitivity.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False)
    )
    (OUT / "board_mesh.json").write_text(
        json.dumps(board(reference=mesh_reference), indent=2, allow_nan=False)
    )
