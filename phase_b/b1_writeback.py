"""B1: Prior-decoupled, edge-preserving bilateral Laplacian + ARAP surface write-back."""
import copy
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from scipy.spatial import cKDTree

from dynamic_scene_study import gpu
from fixed_candidate_study import OUT as CANDIDATES
from geometry import project
from oracle_propagation_study import load_base

OUT = Path("runs/phase_b/b1_writeback")


def surfel_normals_from_quats(quats):
    """Extract unit normal (local z-axis) from 2DGS quaternions (w, x, y, z)."""
    q = quats / np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    nx = 2.0 * (x * z + w * y)
    ny = 2.0 * (y * z - w * x)
    nz = 1.0 - 2.0 * (x * x + y * y)
    n = np.stack([nx, ny, nz], axis=-1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)


def bilateral_surfel_graph(
    means,
    quats,
    depth0,
    seed_xy,
    scale,
    *,
    k=12,
    sigma_x_ratio=0.045,
    sigma_z_rel=0.035,
    z_cut_rel=0.055,
    cos_cut=0.80,
):
    """Build symmetric edge-stopping bilateral graph Laplacian over canonical surfels."""
    n_pts = len(means)
    tree = cKDTree(means)
    dists, nbrs = tree.query(means, k=k + 1)
    src = np.repeat(np.arange(n_pts), k)
    dst = nbrs[:, 1:].ravel()
    d = dists[:, 1:].ravel()

    z_all = depth0[seed_xy[:, 1], seed_xy[:, 0]].astype(np.float64)
    z_i, z_j = z_all[src], z_all[dst]
    z_min = np.maximum(np.minimum(z_i, z_j), 1e-4)
    z_rel = np.abs(z_i - z_j) / z_min

    normals = surfel_normals_from_quats(quats)
    cos_ang = np.abs((normals[src] * normals[dst]).sum(-1))

    sigma_x = max(sigma_x_ratio * scale, 1e-4)
    w_x = np.exp(-0.5 * (d / sigma_x) ** 2)
    w_z = np.exp(-0.5 * (z_rel / sigma_z_rel) ** 2)
    # Hard edge-stopping gate across fold/occlusion depth jumps or sharp normal creases
    valid_edge = (z_i > 0) & (z_j > 0) & (z_rel <= z_cut_rel) & (cos_ang >= cos_cut)
    w = np.where(valid_edge, w_x * w_z * cos_ang, 0.0).astype(np.float64)

    keep = w > 1e-4
    src, dst, w = src[keep], dst[keep], w[keep]
    W = sp.csr_matrix((w, (src, dst)), shape=(n_pts, n_pts))
    W = 0.5 * (W + W.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    L = sp.diags(deg) - W
    # Extract undirected edges for ARAP regularizer
    coo = sp.triu(W, k=1).tocoo()
    return L.tocsc(), np.stack([coo.row, coo.col], axis=1).astype(np.int64), coo.data.astype(np.float32)


def solve_bilateral_field(L, control_ids, control_shifts, control_weights=None, *, lam_anchor=0.50, lam_ctrl=15.0):
    """Solve screened-Poisson harmonic interpolation for smooth edge-preserving 3D shifts + confidence."""
    n_pts = L.shape[0]
    if len(control_ids) == 0:
        return np.zeros((n_pts, 3), dtype=np.float32), np.zeros(n_pts, dtype=np.float32)
    w = np.ones(len(control_ids), dtype=np.float64) if control_weights is None else np.asarray(control_weights, dtype=np.float64)
    diag_ctrl = np.zeros(n_pts, dtype=np.float64)
    rhs_shift = np.zeros((n_pts, 3), dtype=np.float64)
    rhs_conf = np.zeros(n_pts, dtype=np.float64)
    for idx, shift, wi in zip(control_ids, control_shifts, w):
        diag_ctrl[idx] += lam_ctrl * wi
        rhs_shift[idx] += lam_ctrl * wi * shift
        rhs_conf[idx] += lam_ctrl * wi
    A = (L + sp.diags(lam_anchor + diag_ctrl)).tocsc()
    solver = spla.factorized(A)
    delta_field = np.stack([solver(rhs_shift[:, d]) for d in range(3)], axis=-1).astype(np.float32)
    conf = np.clip(solver(rhs_conf), 0.0, 1.0).astype(np.float32)
    return delta_field, conf


def confidence_prior_weights(base, active_ids, active_conf, poses, fields, K, shape, radius=5):
    """Per-pixel retention weight (1 - conf) for the old monocular prior across all fit frames."""
    keep_w = np.ones((len(poses), shape[0], shape[1]), dtype=np.float32)
    if not len(active_ids):
        return keep_w
    means = base.model.params["means"].detach().cpu().numpy()[active_ids]
    with torch.no_grad():
        for i, (p, f) in enumerate(zip(poses, fields)):
            off = base.offsets(gpu(f)).cpu().numpy()[active_ids]
            uv, z = project(means + off, K, p)
            ok = (z > 0) & np.isfinite(uv).all(-1)
            conf_map = np.zeros(shape, dtype=np.float32)
            for (u, v), c in zip(np.rint(uv[ok]).astype(int), active_conf[ok]):
                if 0 <= u < shape[1] and 0 <= v < shape[0]:
                    # Stamp smooth confidence disk
                    u0, u1 = max(0, u - radius), min(shape[1], u + radius + 1)
                    v0, v1 = max(0, v - radius), min(shape[0], v + radius + 1)
                    conf_map[v0:v1, u0:u1] = np.maximum(conf_map[v0:v1, u0:u1], float(c))
            keep_w[i] = np.clip(1.0 - conf_map, 0.0, 1.0)
    return keep_w


def weighted_depth_loss(depth, alpha, target, pixel_weight, scale):
    valid = (target > 0) & (alpha.detach() > 0.15) & (pixel_weight > 1e-3)
    relative = (depth - target).abs() / target.clamp_min(scale * 0.1)
    num = torch.where(valid, pixel_weight * relative.clamp(max=1.0), torch.zeros_like(relative)).sum()
    den = torch.where(valid, pixel_weight, torch.zeros_like(pixel_weight)).sum().clamp_min(1.0)
    return num / den


def fit_b1(
    base,
    fixed,
    delta_field,
    conf,
    edges,
    edge_weights,
    *,
    prior_keep_w=None,
    conf_thresh=0.05,
    target_weight=1.2,
    arap_weight=0.25,
):
    """Prior-decoupled, ARAP-regularized 36-step surfel refit."""
    model = copy.deepcopy(base)
    active = np.flatnonzero(conf >= conf_thresh)
    ids_t, expected_t, w_t = None, None, None
    with torch.no_grad():
        if len(active):
            ids_t = torch.as_tensor(active, dtype=torch.long, device="cuda")
            w_t = gpu(conf[active])
            expected_t = model.model.params["means"][ids_t].detach() + gpu(delta_field[active])
            model.model.params["means"][ids_t] = expected_t.clone()
        init_means = model.model.params["means"].detach().clone()

    # Keep only ARAP edges touching at least one active surfel for speed and locality
    edge_i_t, edge_j_t, edge_w_t, rest_vec_t = None, None, None, None
    if len(active) and len(edges) and arap_weight > 0:
        active_mask = np.zeros(len(conf), dtype=bool)
        active_mask[active] = True
        local_e = active_mask[edges[:, 0]] | active_mask[edges[:, 1]]
        if local_e.any():
            ei = edges[local_e, 0]
            ej = edges[local_e, 1]
            edge_i_t = torch.as_tensor(ei, dtype=torch.long, device="cuda")
            edge_j_t = torch.as_tensor(ej, dtype=torch.long, device="cuda")
            edge_w_t = gpu(edge_weights[local_e])
            rest_vec_t = init_means[edge_i_t] - init_means[edge_j_t]

    rgb, depths, masks, poses = fixed["rgb"], fixed["depths"], fixed["masks"], fixed["poses"]
    steps, seed = fixed["steps"], fixed["seed"]
    if prior_keep_w is None:
        prior_keep_w = np.ones_like(depths, dtype=np.float32)

    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(len(rgb)) for _ in range((steps + len(rgb) - 1) // len(rgb))])
    image_t, depth_t, pw_t = gpu(rgb), gpu(depths), gpu(prior_keep_w)
    mask_t = torch.as_tensor(masks, device="cuda")
    prior_field = model.field.detach().clone()
    scale = model.model.depth_scale

    for frame in order[:steps]:
        field = prior_field[frame]
        color, depth, alpha, *_ = model.model.render(poses[frame], offsets=model.offsets(field))
        valid = mask_t[frame]
        photo = torch.sqrt((color[valid] - image_t[frame][valid]).square() + 1e-4).mean()
        dloss = weighted_depth_loss(depth, alpha, depth_t[frame], pw_t[frame], scale)
        loss = photo + 0.12 * dloss + 0.05 * (1.0 - alpha[valid]).mean()
        if ids_t is not None:
            cur = model.model.params["means"][ids_t]
            loss += target_weight * ((cur - expected_t).abs().mean(-1) * w_t).sum() / (w_t.sum().clamp_min(1e-6) * scale)
        if edge_i_t is not None:
            cur_vec = model.model.params["means"][edge_i_t] - model.model.params["means"][edge_j_t]
            arap = (((cur_vec - rest_vec_t).square().sum(-1) * edge_w_t).sum() / edge_w_t.sum().clamp_min(1e-6)) / (scale**2)
            loss += arap_weight * arap
        loss += 0.005 * model.model.texture().square().mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss in B1 fit")
        model.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*model.model.params.values(), model.field], 2.0)
        model.optimizer.step()
    return model


def map_nodes_to_surfels(base, selected_nodes, delta, nodes):
    means = base.model.params["means"].detach().cpu().numpy()
    if not len(selected_nodes):
        return np.array([], dtype=int), np.zeros((0, 3), dtype=np.float32)
    dist, match = cKDTree(means).query(nodes[selected_nodes])
    ok = dist < 0.065 * base.model.depth_scale
    pins, first = np.unique(match[ok], return_index=True)
    owners = selected_nodes[ok][first]
    return pins.astype(int), delta[owners].astype(np.float32)


def benchmark_b1():
    """Compare Phase A soft_single vs B1 bilateral+ARAP+prior-decoupled on active EndoEgoSim clips."""
    OUT.mkdir(parents=True, exist_ok=True)
    prev_act = json.loads(Path("runs/writeback_actuator/summary.json").read_text())["endoegosim"]
    summary = {}
    for seq in ("seq_00900187", "seq_00900346", "seq_00900669"):
        base, fixed, seed_xy, xy, nodes, motion, labels, units, test_fields, test_cameras = load_base(seq)
        with np.load(CANDIDATES / seq / "audit.npz") as audit:
            delta = audit["delta"]
            sel_oracle = np.flatnonzero(audit["selected_oracle"])
        with np.load(CANDIDATES / seq / "depths.npz") as deps:
            truth = deps["reference"]

        means = base.model.params["means"].detach().cpu().numpy()
        quats = base.model.params["quats"].detach().cpu().numpy()
        K = base.model.K[0].cpu().numpy()
        shape = fixed["depths"].shape[1:]

        L, edges, ew = bilateral_surfel_graph(means, quats, fixed["depths"][0], seed_xy, base.model.depth_scale)
        ctrl_ids, ctrl_shifts = map_nodes_to_surfels(base, sel_oracle, delta, nodes)
        delta_field, conf = solve_bilateral_field(L, ctrl_ids, ctrl_shifts)
        active = np.flatnonzero(conf >= 0.05)
        keep_w = confidence_prior_weights(base, active, conf[active], fixed["poses"], motion, K, shape)

        def render(m):
            return np.stack([m.capture(p, f)[1] * units for p, f in zip(test_cameras, test_fields)])

        m_zero_matched = fit_b1(
            base, fixed, np.zeros_like(delta_field), np.zeros_like(conf), edges, ew, prior_keep_w=keep_w
        )
        m_b1 = fit_b1(base, fixed, delta_field, conf, edges, ew, prior_keep_w=keep_w)
        z0 = render(m_zero_matched)
        zb = render(m_b1)
        z_base = render(base)

        # Direct placement footprint
        m_dir = copy.deepcopy(base)
        with torch.no_grad():
            m_dir.model.params["means"] += gpu(np.where(conf[:, None] >= 0.05, delta_field, 0.0))
        z_dir = render(m_dir)

        common = (truth > 0) & (z0 > 0) & (zb > 0) & (z_base > 0)
        footprint = common & (np.abs(z_dir - z_base) > 0.01)
        e0, eb = np.abs(z0 - truth), np.abs(zb - truth)
        whole_gain = float(e0[common].mean() - eb[common].mean())
        fp_gain = float(e0[footprint].mean() - eb[footprint].mean()) if footprint.any() else None

        old_ss = prev_act[seq]["arms"]["oracle_soft_single"]
        old_rd = prev_act[seq]["arms"]["oracle_region_decoupled"]
        summary[seq] = dict(
            k=int(len(sel_oracle)),
            active_surfels=int(len(active)),
            bilateral_edges=int(len(edges)),
            phase_a_soft_whole_gain_mm=old_ss["whole_gain_mm"],
            step_a2_decoupled_whole_gain_mm=old_rd["whole_gain_mm"],
            b1_whole_gain_mm=whole_gain,
            b1_footprint_rays=int(footprint.sum()),
            b1_footprint_gain_mm=fp_gain,
            b1_whole_mae_mm=float(eb[common].mean()),
            b1_ctrl_mae_mm=float(e0[common].mean()),
        )
        print(
            f"B1 {seq} (k={len(sel_oracle):>2}, active={len(active):>4} surfels, edges={len(edges):>5}): "
            f"whole gain PhaseA={old_ss['whole_gain_mm']:+.5f} -> A2={old_rd['whole_gain_mm']:+.5f} -> B1={whole_gain:+.5f} mm | "
            f"B1 footprint ({footprint.sum()} rays)={fp_gain:+.4f} mm",
            flush=True,
        )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    cv2.setNumThreads(2)
    benchmark_b1()
