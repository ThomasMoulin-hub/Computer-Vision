# IMA Coursework Repository

This repository aggregates multiple independent practical assignments (TPs) from the IMA curriculum (image processing, inverse problems, probabilistic filtering, geometry, calibration, homographies, mesh processing, variational methods, VAE, etc.).

The code base mixes Python scripts, Jupyter notebooks, C++ code (CGAL), and various datasets (MAT images, TIFF images, STL/XYZ point clouds, etc.). This README summarizes the main methods, classes and algorithms implemented in plain source files. Notebook content is thematically described.

> NOTE: A hard‑coded Bearer token is present in `TP1_Motion_Estimation_Pour_etudiants_2024/ChatGPT.py`. Remove or redact it before any public release.

## Directory Overview (High Level)
- `TP-Kalman-Filtering/` — Kalman filter concepts (simulation + notebook)
- `TP-Particle-Filtering/` — Generic particle filter implementation + usage notebooks
- `TP1_Motion_Estimation_Pour_etudiants_2024/` & `TP2_Motion_Estimation_Pour_etudiants_2024/` — Motion estimation (block matching, optical flow) notebooks + data
- `GraphCut/` — Graph cut segmentation notebooks
- `TP-Variational Methods/` — Total variation denoising & quadratic regularization
- `TP 5 - homography estimation-20240318/` — Planar homography estimation notebooks
- `TP6 - Callibration/` — Camera calibration notebook & chessboard images
- `IMA208TP/` — Mesh & point cloud processing (Delaunay, reconstruction C++ + Python examples) and STL files
- `IMA206/CourseProject/IMA206_project-main/Isaya_Impl/` — Optimization routines for a sparse reconstruction / unfolded network (AtasiNet)
- `IMA206/TP VAE/` — Variational Autoencoder notebook

## Core Python Classes & Functions
Below: scripts (not notebooks) and their public interfaces.

### 1. Kalman Simulation (`TP-Kalman-Filtering/robot_simulation.py`)
Class: `RobotSimulation`
- `__init__(x0=0, velocity=1, measurement_std=0.0, process_std=0.0)` Initialize 1D constant velocity robot with Gaussian process & measurement noise.
- `move(dt=1.0)` Propagate true position using velocity + process noise.
- `locate()` Return noisy position measurement.
- `move_and_locate()` Convenience: move then measure.
Usage: Provides synthetic data for Kalman filtering exercises.

### 2. Particle Filter (`TP-Particle-Filtering/particle_filter.py`)
Class: `ParticleFilter`
- `__init__(dim_x, n_particles=100, tau=0.5, forward=None, likelihood=None)` Generic particle filter. Inject custom state propagation (`forward`) and measurement likelihood (`likelihood`).
- `resample(tau=None)` Systematic importance resampling when effective sample size `N_eff` below threshold `tau * N`.
- `predict(forward=None)` Apply forward model to all particles.
- `update(z, likelihood=None)` Update weights using measurement likelihoods; normalizes weights.
- `state_expectation()` Weighted empirical mean of particles.
Notes:
- Default `forward` = identity (no motion), default `likelihood` = constant (uninformative).
- Extensible by passing arbitrary vectorized functions.

### 3. Variational Methods (`TP-Variational Methods/tp_ima203_variatio.py`)
Image processing & optimization utilities for denoising.

Display & I/O:
- `viewimage(im, normalise=True, MINI=0.0, MAXI=255.0, titre='')` Save & open grayscale image in GIMP or display via Bokeh (notebook/colab modes).
- `imread(path)` Load image as `float32`.

Linear filtering & degradation:
- `appfiltre(u, K)` Apply linear filter via FFT convolution.
- `degrade_image(im, br)` Add Gaussian noise with std `br`.

Discrete differential operators:
- `gradx(I)` Forward difference in x (Neumann boundary).
- `grady(I)` Forward difference in y (Neumann boundary).
- `div(px, py)` Divergence (adjoint of gradient) with boundary handling.

Total variation (TV) related:
- `gradient_TV(v, u, lamb)` Gradient of quadratic+TV functional (periodic style via convolution kernels).
- `gradient_TV_nonperiodique(v, u, lamb)` Gradient using explicit Neumann differences.
- `norme_VT(I)` Isotropic total variation (periodic convolution version).
- `norme_VT_nonperiodique(u)` Isotropic total variation (non-periodic).
- `E2_nonperiodique(u, v, lamb)` Energy: `lamb * TV(u) + ||u - v||^2`.

Optimization routines:
- `resoud_quad_fourier(K, V)` Solve least squares: minimize Σ||K_i *conv* im − V_i||² in Fourier domain.
- `minimisation_quadratique(v, lamb)` Closed-form quadratic regularization result minimizing `||u - v||^2 + lamb * ||∇u||^2` (via Fourier solution).
- `minimise_TV_gradient(v, lamb, pas, nbpas)` Gradient descent on TV denoising energy (constant step size `pas`). Returns `(u, Energ)`.
- `projection(I, a, itmax)` Projection onto TV subgradient set G_a (Chambolle algorithm core).
- `vartotale_Chambolle(v, lamb, itmax=100)` Chambolle TV denoising using projection.

Misc:
- `norm2(x)` Euclidean norm.

### 4. Mesh / Point Cloud Sampling (`IMA208TP/SimpleFiltering.py`)
Script (no functions) that:
- Loads `Bunny.xyz` point cloud.
- Computes 3D Delaunay triangulation (SciPy).
- Iterates tetrahedra printing triples of vertex coordinates (prototype for further processing such as circumscribed spheres / filtering).

### 5. Sparse Reconstruction Optimization (`Isaya_Impl/optim_w.py`)
Class: `WOptimizer`
- `__init__(A)` Store dictionary / system matrix `A`.
- `objective(W_flat, A)` Minimize `||W^T A||` (flattened representation).
- `constraint(W_flat, A)` Enforce row-wise constraints `W[i] · A[i] = 1`.
- `callback(W_flat)` Logs progress (norm of `W^T A`).
- `minimize_pseudo_inverse(A=None)` Run SLSQP constrained optimization to produce matrix `W` (pseudo-inverse like), returning `W^T` with constraints satisfied.

### 6. Unfolded Thresholding Network (`Isaya_Impl/atasi.py`)
Class: `AtasiNet`
- `__init__(A)` Initialize with system matrix and embedded `WOptimizer`.
- `eta_threshold(z, theta)` Elementwise soft-thresholding.
- `precompute_w(A=None)` Compute optimized `W` via `WOptimizer`.
- `run_algorithm(y, A, mu, beta, K)` Iterative reconstruction for measurement `y`: updates `gamma` with adaptive thresholds `theta_k` (LISTA-like). Returns final `gamma` and last `theta_k`.
- `train(Y, A, K, epochs, learning_rate=0.01)` Naïve training loop updating `mu` and `beta` over dataset `Y` (simplified gradient heuristics).
- `__call__(y, A, mu, beta, K)` Convenience wrapper for `run_algorithm`.
Important Implementation Notes:
- BUG: Inside `run_algorithm`, call is `self.precompute_W()` but defined method is `precompute_w` (lowercase). Needs rename or correction.
- Threshold formula uses `epsilon = 0.005 * max(|y|)` for numerical stability.

### 7. C++ Delaunay Reconstruction (`IMA208TP/reconstruct.cpp`)
Program Outline:
- Reads XYZ point file from argv[1].
- Inserts points into 3D Delaunay triangulation (CGAL).
- Iterates finite cells printing tetrahedron vertex coordinates.
- TODOs (pending):
  - Apply Delaunay filtering based on facet criteria (e.g., radius of circumsphere, dihedral angles).
  - Export filtered surface as STL (normal vectors currently unspecified; may use (0,0,0) per note).
Build (example):
```bash
cmake -DCMAKE_BUILD_TYPE=Release .
cmake --build . --config Release
```
Additional dependency: CGAL & its prerequisites (Boost, GMP, MPFR). Adapt `CGAL_DIR` if installed locally.

## Notebooks (Themes & Content)
- Kalman Filtering: Derivation of 1D/ND Kalman equations; usage of `RobotSimulation` for synthetic measurements.
- Particle Filtering: Comparison SIS vs SIR (resampling threshold `tau`), nonlinear likelihood examples.
- Motion Estimation: Block matching, optical flow preliminaries on CIF sequences (`akiyo`, `flower`, `ball`).
- GraphCut: Energy formulation, data vs smoothness terms, interactive segmentation.
- Homographies: Estimation from planar correspondences, rectification examples (`Feuille*`, `uttower_*`).
- Mesh / Point Cloud: Triangulation quality, simplification thresholds, surface export.
- Variational Methods: Quadratic vs TV denoising comparisons, parameter sweeps (`lambda` selection).
- Calibration: Camera intrinsics/extrinsics from chessboard patterns.
- VAE: Latent space exploration for image generative modeling.
- Course Project (IMA206): Sparse inverse problem solved via learned iterative (AtasiNet) vs classical optimization.

## Data Assets
- `*.mat` video/image sequences for motion estimation.
- `*.tif` standard test images (e.g. `lena.tif`).
- `stf-files/*.stl` mesh samples at different simplification thresholds `t0,...`.
- `*.xyz` point clouds (`Bunny.xyz`, `Bimba.xyz`).
- `*.png` intermediate reconstruction or filtering outputs.

## Installation & Environment
Python (recommend virtual environment):
```bash
pip install numpy scipy matplotlib scikit-image requests bokeh
```
Optional (depending on notebooks):
```bash
pip install soundfile
```
C++ (CGAL): Ensure CGAL, Boost, GMP, MPFR installed; configure `CMakeLists.txt` (already present in `IMA208TP/`).

## Usage Examples
Particle Filter (conceptual):
```python
from particle_filter import ParticleFilter
import numpy as np
forward = lambda P: P + np.random.randn(*P.shape)*0.1
likelihood = lambda P,z: np.exp(-0.5*((P[:,0]-z)/0.5)**2)
pf = ParticleFilter(dim_x=1, n_particles=500, tau=0.5, forward=forward, likelihood=likelihood)
pf.particles = np.random.randn(500,1)
for t in range(50):
    pf.resample()
    pf.predict()
    z = 0.0 + 0.1*np.random.randn()
    pf.update(z)
    est = pf.state_expectation()
```
TV Denoising (gradient descent):
```python
from tp_ima203_variatio import degrade_image, minimise_TV_gradient, imread
im = imread('lena.tif')
noisy = degrade_image(im, 25)
restored, energy = minimise_TV_gradient(noisy, lamb=1, pas=0.1, nbpas=50)
```

