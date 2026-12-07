# OAR-Endo3D: Ego-Motion-Guided 2D–3D Surface Reconstruction Under Geometric Observability for Monocular Endoscopy

Official PyTorch implementation, pretrained checkpoints, sample endoscopic windows, multi-cohort evaluation `.npz`/`.json` ledgers, foundation-model wrappers (`VGGT`, `Endo3R`, `Depth-Anything-V2`), and reproduction scripts for:

> **Ego-Motion-Guided 2D–3D Surface Reconstruction Under Geometric Observability for Monocular Endoscopy**  
> Ranyang Li, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, Chao Fan, and Junjun Pan*

<p align="center">
  <img src="figures/fig01_overview.png" width="96%" alt="OAR Architecture and Observability Overview"/>
</p>

---

## Overview

Reconstructing metric, temporally coherent 3D mucosal surfaces from monocular endoscopic video requires disentangling camera ego-motion from non-rigid tissue deformation under narrow baselines, coaxial specularities, and scarce texture. Auditing self-verifying virtual-view and dynamic Gaussian splatting pipelines across rigid phantoms, porcine stereo surgery, persistent-material deformable simulations, and active time-of-flight (ToF) *ex vivo* porcine organs reveals systematic **reprojection-to-geometry decoupling**.

This repository provides the complete source code, pretrained checkpoints, sample sequences, and archived evaluation outputs for both our standalone observability audit and **Observability-Aware Refinement (OAR)**:

1. **Static-Anchor Ego-Motion & Camera-Compensated 2D–3D Motion Lifting** (`endosim/`, `dynamic_motion.py`, `material_motion.py`, `splat.py`, `pose_refine.py`, `prototype.py`): Paired-frame static-anchor initialization ($w_s(u)$), $\mathrm{SE}(3)$ ego-motion estimation (interchangeable with `VGGT-BA`, `Endo3R`, and `Depth-Anything-V2`), camera-compensated 2D–3D surfel displacement lifting $d_t(X)$, and differentiable planar 2D Gaussian surfel (`2DGS`) fitting.
2. **Standalone Check-Frame Observability Diagnostic** (`verification_snr_study.py`, `phase_b/b2_verifier.py`, `track_verification.py`): Leakage-free $\mathcal{F}/\mathcal{C}/\mathcal{T}$ window partitioning, $2\times 2$ check-frame pose–motion SNR attribution, and offline disjoint Huber-IRLS `Anchor-PnP` with directional minimum-detectable-shift (`MDS`) auditing ($\Delta u_j \ge 0.35\,\mathrm{px},\; \Delta u_j/e_{0,j} \ge 0.25$).
3. **Unsupervised 18/36-DoF Degeneracy Selection & Multi-Frame Triangulation** (`phase_b/b5_joint_ba.py`, `phase_b/b3_proposals.py`, `real_mvs.py`): Unsupervised pure-rotation (18-DoF) versus rigid bundle-adjustment (36-DoF) model selection on static fit-frame anchors, routing parallax-certified windows to gauge-normalized Huber-IRLS acquired multi-frame ray triangulation and near-rotational windows to variance-minimizing projective depth fusion (bypassing noisy online check re-gating).
4. **Edge-Stopping Bilateral Write-Back & Cross-Frame Startup Stereo Sizing** (`phase_b/b1_writeback.py`, `phase_b/b4_metric_init.py`, `writeback_actuator_study.py`, `metric_initial.py`): Anisotropic bilateral $k$-NN surfel graph diffusion with footprint-selective depth-prior relaxation ($\tilde{\lambda}_z(m) = \lambda_z(1-\gamma_m)$), alongside uniform startup global stereo ($s_0$) and cross-frame consistent 3-DoF Huber planar stereo calibration ($s(u,v)$) for longitudinal physical tissue sizing.

<p align="center">
  <img src="figures/fig09_visual_comparisons.png" width="96%" alt="40-Panel Multi-Cohort Qualitative Gallery"/>
</p>

---

## Repository Contents (Code, Checkpoints, Sample Sequences, & `.npz` Tensors)

- **`checkpoints/`**:
  - `static_anchor_resnet18_best.pth` (`79.8 MB`): Frozen paired-warp static-anchor ResNet-18 ego-motion & depth initializer trained on development simulation molds.
  - `raft_small_C_T_V2-01064c6d.pth` (`3.8 MB`): Pretrained RAFT-Small optical-flow weights.
  - `SHA256SUMS.txt`: SHA-256 checksums for all checkpoints (including `DLNR_Middlebury.pth` hosted in [Releases `v1.0.0`](https://github.com/liranyang123456-commits/OAR-Endo3D/releases/tag/v1.0.0)).
- **`data/sim_dev_windows/`**: 26-frame endoscopic RGB windows (`000000.png`–`000025.png`) and metadata across all 6 `Sim-Dev` deformable simulation clips (`seq_00900141`, `179`, `187`, `346`, `528`, `669`).
- **`runs/`**:
  - Complete per-sequence and pooled quantitative `.json` / `.csv` evaluation ledgers across all 55 sequences (`C3VD`, `SCARED`, `Deformable Simulation`, and `DRENDS ToF`).
  - Dense `.npz` reconstructed depth/prediction arrays, 3D surfel point clouds (`track_surfels.npz`, `evaluation_rays.npz`, `predictions.npz`, `heldout_depths.npz`, `keyframe_depths.npz`), and endoscopic `.png` windows (`runs/drends_physical/`, `runs/metric_initial/`, `runs/phase_b/`, `runs/persistent_material_study/`).
- **`endosim/` & `phase_b/` & `reproduce/`**: Self-contained model definitions, OAR refinement operators, statistical tests (Wilcoxon, 10,000-resample bootstrap CIs, Holm–Bonferroni), and automated table/figure generators.
- **`figures/`**: High-resolution `.png` previews of all 10 manuscript figures (`fig01`–`fig10`).
- **[GitHub Release `v1.0.0` Archives](https://github.com/liranyang123456-commits/OAR-Endo3D/releases/tag/v1.0.0)** (large binary bundles > 100 MB):
  - `DLNR_Middlebury.pth` (`219.2 MB`): Pretrained stereo matching checkpoint for TVR virtual-view baseline reproduction.
  - `c3vd_scared_25clips_depths_and_renders.zip`: Complete 25-clip C3VD & external SCARED `.npz` depth tensors and virtual stereo `.png` renders.
  - `deformable_convergence_and_4dgs_npz.zip`: Multi-seed 36–720 step convergence `.npz` arrays and Endo-4DGS comparison tensors.
  - `sim_dev_6clips_full_dataset.zip`: Full raw 6-sequence `Sim-Dev` dataset (RGB, reference depth, camera trajectories, and persistent 3D material truth).

---

## Environment Setup

Tested on Linux (Ubuntu / WSL2) with an NVIDIA GeForce RTX 5090 GPU, Python 3.10, PyTorch 2.8.0, and CUDA 12.8:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

---

## Reproducing Core Experiments & Figures

```bash
# 1. Rigid C3VD 2x2 pose-depth BA & external 18-clip SCARED shared-ray audit
python run_c3vd_study.py
python fusion_weight_study.py
python scared_study.py

# 2. Deformable 2x2 check-frame SNR attribution, write-back, & boundary rollback
python rgb_depth_factorial.py
python verification_snr_study.py
python writeback_actuator_study.py
python local_rollback_study.py

# 3. Zero-retuning OAR across unseen simulation anatomy & external DRENDS ToF organs
python -m phase_b.b5_joint_ba
python -m phase_b.b6_extension_validation
python -m phase_b.b7_drends_baselines
python -m phase_b.b8_public_frontend
python -m phase_b.b4_metric_init
python -m phase_b.b9_statistics

# 4. Regenerate quantitative tables & figures directly from archived runs/
python reproduce/build_sier_figures_and_tables.py
python reproduce/build_visual_comparison_figure.py
```

---

## Public Benchmark Datasets

- **C3VD & C3VDv2**: [https://durrlab.github.io/C3VD/](https://durrlab.github.io/C3VD/)
- **SCARED**: [https://endovissub2019-scared.grand-challenge.org/](https://endovissub2019-scared.grand-challenge.org/)
- **DRENDS Active-ToF Robotic Endoscopy**: [https://doi.org/10.5281/zenodo.17598453](https://doi.org/10.5281/zenodo.17598453) (CC BY 4.0)

## License

Released under the [MIT License](LICENSE).
