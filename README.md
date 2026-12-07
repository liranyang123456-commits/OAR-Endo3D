# OAR-Endo3D: Ego-Motion-Guided 2D–3D Surface Reconstruction Under Geometric Observability for Monocular Endoscopy

Official PyTorch implementation, standalone check-frame observability diagnostic, foundation-model wrappers (`VGGT`, `Endo3R`, `Depth-Anything-V2`), and reproducible multi-cohort evaluation scripts for:

> **Ego-Motion-Guided 2D–3D Surface Reconstruction Under Geometric Observability for Monocular Endoscopy**  
> Ranyang Li, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, Chao Fan, and Junjun Pan*

---

## Overview

Reconstructing metric, temporally coherent 3D mucosal surfaces from monocular endoscopic video requires disentangling camera ego-motion from non-rigid tissue deformation under narrow baselines, coaxial specularities, and scarce texture. Auditing self-verifying virtual-view and dynamic Gaussian splatting pipelines across rigid phantoms, porcine stereo surgery, persistent-material deformable simulations, and active time-of-flight (ToF) *ex vivo* porcine organs reveals systematic **reprojection-to-geometry decoupling**.

This repository provides the source code for both our diagnostic audit and **Observability-Aware Refinement (OAR)**:

1. **Static-Anchor Ego-Motion & Camera-Compensated 2D–3D Motion Lifting** (`dynamic_motion.py`, `material_motion.py`, `splat.py`, `pose_refine.py`, `prototype.py`): Paired-frame static-anchor initialization ($w_s(u)$), $\mathrm{SE}(3)$ ego-motion estimation (interchangeable with `VGGT-BA`, `Endo3R`, and `Depth-Anything-V2`), camera-compensated 2D–3D surfel displacement lifting $d_t(X)$, and differentiable planar 2D Gaussian surfel (`2DGS`) fitting.
2. **Standalone Check-Frame Observability Diagnostic** (`verification_snr_study.py`, `phase_b/b2_verifier.py`, `track_verification.py`): Leakage-free $\mathcal{F}/\mathcal{C}/\mathcal{T}$ window partitioning, $2\times 2$ check-frame pose–motion SNR attribution, and offline disjoint Huber-IRLS `Anchor-PnP` with directional minimum-detectable-shift (`MDS`) auditing ($\Delta u_j \ge 0.35\,\mathrm{px},\; \Delta u_j/e_{0,j} \ge 0.25$).
3. **Unsupervised 18/36-DoF Degeneracy Selection & Multi-Frame Triangulation** (`phase_b/b5_joint_ba.py`, `phase_b/b3_proposals.py`, `real_mvs.py`): Unsupervised pure-rotation (18-DoF) versus rigid bundle-adjustment (36-DoF) model selection on static fit-frame anchors, routing parallax-certified windows to gauge-normalized Huber-IRLS acquired multi-frame ray triangulation and near-rotational windows to variance-minimizing projective depth fusion (bypassing noisy online check re-gating).
4. **Edge-Stopping Bilateral Write-Back & Cross-Frame Startup Stereo Sizing** (`phase_b/b1_writeback.py`, `phase_b/b4_metric_init.py`, `writeback_actuator_study.py`, `metric_initial.py`): Anisotropic bilateral $k$-NN surfel graph diffusion with footprint-selective depth-prior relaxation ($\tilde{\lambda}_z(m) = \lambda_z(1-\gamma_m)$), alongside uniform startup global stereo ($s_0$) and cross-frame consistent 3-DoF Huber planar stereo calibration ($s(u,v)$) for longitudinal physical tissue sizing.
5. **Multi-Cohort Benchmarks, Dynamic Baselines, & Statistical Protocol** (`scared_study.py`, `drends_physical.py`, `drends_metrology.py`, `convergence_study.py`, `phase_b/b6_extension_validation.py`, `phase_b/b7_drends_baselines.py`, `phase_b/b8_public_frontend.py`, `phase_b/b9_statistics.py`, `reproduce/`): Complete evaluation pipelines across 55 sequences spanning **C3VD**, **SCARED / SCARED-C**, **Deformable Persistent-Material Simulation (including unseen castings & C3VDv2)**, and **DRENDS Active-ToF *Ex Vivo* Porcine Organs**, with exact two-sided Wilcoxon tests, 10,000-resample bootstrap 95% CIs, and Holm–Bonferroni multiplicity control.

---

## Environment Setup

Tested on Linux (Ubuntu / WSL2) with an NVIDIA GeForce RTX 5090 GPU, Python 3.10, PyTorch 2.8.0, and CUDA 12.8:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

External baseline/backbone repositories (`VGGT`, `Endo3R`, `Depth-Anything-V2`, `GS2Mesh` DLNR, `Endo-4DGS`, `EndoGaussian`) can be cloned under `.local/vendor/` as invoked by the adapter modules (`endo3r_init.py`, `phase_b/b7_drends_baselines.py`, `phase_b/b8_public_frontend.py`).

---

## Reproducing Core Experiments

### 1. Rigid C3VD $2\times 2$ Pose–Depth BA & External 18-Clip SCARED Shared-Ray Audit
```bash
# Run C3VD 2x2 pose-depth factorial and acquired R20 vs. virtual stereo evaluation
python run_c3vd_study.py
python fusion_weight_study.py

# Run external 18-clip SCARED stereo evaluation & SCARED-C scale degeneracy audit
python scared_study.py
```

### 2. Deformable $2\times 2$ Check-Frame SNR Attribution, Write-Back, & Boundary Rollback
```bash
python rgb_depth_factorial.py
python verification_snr_study.py
python writeback_actuator_study.py
python local_rollback_study.py
```

### 3. Zero-Retuning OAR Across Unseen Simulation Anatomy & External DRENDS ToF Organs
```bash
# Sim-Dev ablation & frozen OAR parameter verification
python -m phase_b.b5_joint_ba

# Zero-retuning transfer to 20 held-out unseen-anatomy simulation clips & DRENDS ex vivo ToF
python -m phase_b.b6_extension_validation

# 5-way DRENDS ToF dynamic comparison & signed-bias audit (72-step vs. native 4k EndoGaussian)
python -m phase_b.b7_drends_baselines

# Plug-and-play public front ends (Endo3R + OAR, Depth-Anything-V2 + OAR)
python -m phase_b.b8_public_frontend

# Longitudinal startup global & consistent planar stereo sizing + Holm-Bonferroni statistics
python -m phase_b.b4_metric_init
python -m phase_b.b9_statistics
```

### 4. Regenerate Quantitative Tables & Vector Figures
```bash
python reproduce/build_sier_figures_and_tables.py
python reproduce/build_visual_comparison_figure.py
```

---

## Public Benchmark Datasets

All public datasets are obtained directly from their original authors under their respective licenses:
- **C3VD & C3VDv2**: [https://durrlab.github.io/C3VD/](https://durrlab.github.io/C3VD/)
- **SCARED**: [https://endovissub2019-scared.grand-challenge.org/](https://endovissub2019-scared.grand-challenge.org/)
- **DRENDS Active-ToF Robotic Endoscopy**: [https://doi.org/10.5281/zenodo.17598453](https://doi.org/10.5281/zenodo.17598453) (CC BY 4.0)

## License

This code repository is released under the [MIT License](LICENSE).
