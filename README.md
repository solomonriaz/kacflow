# kacflow

**Can a model hear the shape of a drum?**

A drum's shape sets the frequencies it plays. This project goes the other way and rebuilds the shape from 32 frequencies. Some different shapes sound exactly alike, so the model draws several answers instead of blurring them into one. Every answer is checked by solving for its frequencies again from scratch.

Under the hood: flow matching, a transformer that reads the frequencies, and guidance from a differentiable physics solver.

![CI](https://github.com/solomonriaz/kacflow/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)

<p align="center">
  <img src="assets/flow_demo.gif" alt="kacflow OT-CFM + Hellmann-Feynman reconstructing an unseen OOD L-shaped drum from its Dirichlet spectrum" width="680">
</p>

---

## Key Findings

1. **Emergent spectral identifiability (zero uncertainty supervision).** Without being trained on ambiguity labels, 12 independent `HF-CFM` posterior draws collapse to **1 sharp mode** on identifiable shapes (`circle`, `rectangle_2x1`, `annulus`, and even unseen OOD `l_shape` at `0.919` best $O(2)$-IoU), yet spontaneously split into **4 modes** on a cross-topology near-isospectral collision (`IoU = 0.409` between twins) and **9 distinct modes** on the canonical **Gordon–Webb–Wolpert** isospectral drum (`diversity = 0.368`, **21× higher** than a circle).
2. **Mean compromises destroy acoustics; flow matching and physics fix it.** On Gordon–Webb–Wolpert Drum A, the deterministic baseline (`DetNet`) blurs toward a rounded compromise equidistant between the twins (`IoU A = 0.684`, `B = 0.691`) with **`18.94%` exact spectral error**. Unrefined `OT-CFM` cuts spectral error **2.3–2.4×** over `DetNet` on both ID (`5.52% → 2.32%`) and strict OOD (`10.99% → 4.74%`). Adding exact discrete Hellmann–Feynman guidance slashes error to **`0.54%` ID** and **`1.72%` OOD**—the lowest spectral error of all six methods on unseen shape families.
3. **Honest baseline & ablation results.** On in-distribution shapes, dense spectral `k-NN` retrieval is a remarkably strong non-neural baseline (`0.922` $O(2)$-IoU, `0.82%` spectral error), outperforming unrefined neural models on single-sample IoU. Applying the exact Hellmann–Feynman refiner to `DetNet` (`DetNet+HF`) drops ID spectral error from **`5.52% → 0.43%` (12.8×)**, demonstrating clearly that most of the *spectral-fidelity* gain comes from the differentiable PDE solver while `OT-CFM` supplies sharp, multimodal posteriors and better unrefined acoustics.
4. **Breaking the Gordon–Webb–Wolpert tie numerically.** Re-derived directly from the dual Schreier coset graphs of $\mathrm{GL}_3(\mathbb{F}_2)$ acting on the Fano plane $\mathrm{PG}(2, \mathbb{F}_2)$, our exact P2 FEM confirms the pair matches to **`3.12e-15` (Dirichlet)** and **`1.64e-14` (Neumann)** across 20 modes—yet splits by **`10.01%`** under uniform **Robin** boundary elasticity ($\beta = 0.5\text{–}1.0$) and **`≥ 44.5%`** under a single-point tap local density of states (LDOS) echo.

---

## Visual Gallery

### Reconstructions Across In-Distribution & Strict OOD Families
Every column shows a prediction from 32 Dirichlet eigenvalues only; IoU and spectral error are computed by **re-solving each generated SDF from scratch** with the GFCK eigensolver.

<p align="center">
  <img src="assets/reconstructions.png" alt="Reconstructions comparison across ID, OOD, and GWW drums" width="100%">
</p>

### Emergent Spectral Identifiability
Left: posterior diversity ($1 - \text{mean pairwise } O(2)\text{-IoU}$) and greedy mode count across 12 independent draws. Right: exact GFCK spectral error comparing `DetNet` vs. `HF-CFM`.

<p align="center">
  <img src="assets/posterior_identifiability.png" alt="Emergent spectral identifiability across unique, OOD, collision, and GWW drums" width="95%">
</p>

### Gordon–Webb–Wolpert Isospectral Drums & Tie-Breaking Physics

<p align="center">
  <img src="assets/gww_isospectral.png" alt="Gordon-Webb-Wolpert eigenmodes, Robin BC split, LDOS echo, and HF-CFM posterior samples" width="98%">
</p>

### Empirical Near-Isospectral Collisions (12,000 Random Drums)
Searching non-circular pairs ($\text{isoperimetric quotient} < 0.90$) uncovered striking cross-topology collisions—including a simply connected `capsule_arch` and a 1-hole `annulus_hole` matching within **`1.84%`** mean error across 24 Dirichlet modes despite only **`0.41` $O(2)$-IoU**.

<p align="center">
  <img src="assets/collisions.png" alt="Empirical near-isospectral non-congruent collisions" width="88%">
</p>

---

## Mathematical Formulation

### 1. Problem & Canonical $E(2)$ Gauge
Mark Kac (1966) asked whether the Dirichlet Laplacian spectrum $\sigma(-\Delta_\Omega) = \{\lambda_1 \le \lambda_2 \le \dots\}$ uniquely determines a planar domain $\Omega \subset \mathbb{R}^2$. Because the spectrum is invariant under Euclidean isometries $E(2)$ and scales as $\lambda_k(s\Omega) = s^{-2}\lambda_k(\Omega)$, we normalize every drum to unit area ($A = 1$) in a canonical frame (centroid at origin, principal inertia axes aligned, third-moment signs resolving $D_2$ reflections) and report **full $O(2)$-invariant metrics** (maximizing IoU over rotations in $[0, 2\pi)$ and reflections).

### 2. Topology-Agnostic SPD Ghost-Fluid Eigensolver (GFCK)
On any 2D signed distance field $\phi$ ($\phi < 0$ inside $\Omega$, $\phi = 0$ on $\partial\Omega$), we discretize $-\Delta u = \lambda u$ using the symmetric Gibou–Fedkiw–Cheng–Kang ghost-fluid Laplacian. Across each cut edge from interior node $i$ to exterior neighbor $j$ at grid spacing $h$, linear zero-crossing interpolation places the boundary at fraction $\theta_{ij} = \frac{-\phi_i}{\phi_j - \phi_i}$, yielding diagonal contribution $\frac{1}{\theta_{ij} h^2}$ and symmetric off-diagonals $-\frac{1}{h^2}$—strictly SPD for arbitrary non-convex curves, re-entrant corners, and multiply connected (holed) domains without remeshing.

### 3. Exact Discrete Hellmann–Feynman / Hadamard Shape Gradient
Because the assembled GFCK matrix $A(\phi)$ is strictly symmetric, differentiating any non-degenerate eigenpair $A\mathbf{u}_k = \lambda_k \mathbf{u}_k$ ($\|\mathbf{u}_k\|_2 = 1$) requires **no autograd graph through ARPACK**:

$$\frac{\partial \lambda_k}{\partial \theta_{ij}} = \mathbf{u}_k^\top \frac{\partial A}{\partial \theta_{ij}} \mathbf{u}_k = -\frac{u_{k,i}^2}{\theta_{ij}^2 h^2}, \qquad \frac{\partial \theta_{ij}}{\partial \phi_i} = \frac{-\phi_j}{(\phi_j - \phi_i)^2}, \qquad \frac{\partial \theta_{ij}}{\partial \phi_j} = \frac{\phi_i}{(\phi_j - \phi_i)^2}.$$

This is the discrete analogue of the Hadamard shape derivative $\delta\lambda_k = -\oint_{\partial\Omega} (\partial_n u_k)^2 v_n\,ds$. Verified against central finite differences, our analytical gradient matches to **`4.85e-09` max relative error** (`2.87e-09` mean).

### 4. Architecture & Optimal Transport Flow Matching
```mermaid
flowchart LR
  S["Dirichlet Spectrum lambda_1..K"] --> F["Scale-Normalized & Weyl-Detrended Tokens (K_max x 5)"]
  F --> T["Variable-K Spectral Transformer (4L, d=160)"]
  T -->|"global cond + mode tokens"| U["ConditionalFlowUNet (3.90M params, s2d PixelUnshuffle/Shuffle)"]
  X["x_t = (1-t)x_0 + t x_1"] --> U
  U -->|"velocity v_theta(x_t, t, lambda)"| ODE["Heun ODE + CFG (t: 0 -> 1)"]
  ODE -->|"x1_hat endpoint"| HF["Exact GFCK + Hellmann-Feynman Guidance"]
  HF --> OUT["64x64 Canonical SDF (arbitrary topology)"]
```

---

## Verified Benchmark Results

All numbers are taken verbatim from [`results/benchmark.json`](results/benchmark.json) (dataset: `12,000` train / `720` val / `900` ID test across 6 families: `fourier_star`, `convex_polygon`, `nonconvex_polygon`, `superellipse`, `annulus_hole`, `capsule_arch`; `400` strict OOD test across 4 unseen families: `l_shape`, `dumbbell`, `cross_plus`, `two_hole`). Training ran on Apple M4 MPS (`DetNet` 2.77M params, 30 epochs, `val_l1 = 0.0529`; `OT-CFM` 3.90M params, 32 epochs, `val_mse: 0.9705 → 0.0177`).

### PDE Solver Verification

| Check | Result | Theoretical / Reference |
| --- | --- | --- |
| GFCK disk 20-mode convergence ($n=48 \to 128$) | Order **`1.97`** (`3.72% → 0.57%`) | $O(h^2)$ vs. Bessel zeros $j_{m,n}^2$ |
| Conforming P2 FEM square (`subdiv=6 → 14`) | Order **`3.95`** (`0.063% → 0.0022%`) | $O(h^4)$ exact analytic |
| Conforming P2 FEM right isosceles tri (`subdiv=14`) | `0.0114%` ($\lambda_1$ rel error) | Exact $\pi^2(m^2+n^2)$ |
| Hellmann–Feynman gradient vs. central FD | Max **`4.85e-09`**, mean `2.87e-09` | Exact symmetric perturbation |
| GWW Dirichlet (20 modes, P2 FEM `subdiv=8`) | Max rel diff **`3.12e-15`** | Identical ($\lambda_1/4 = 2.5437$ vs. Driscoll `2.5379`) |
| GWW Neumann (modes 2–20, P2 FEM `subdiv=8`) | Max rel diff **`1.64e-14`** | Identical |
| GWW Robin ($\beta = 0.5$ / $1.0$, P2 FEM `subdiv=6`) | Splits by **`10.01%`** / **`9.97%`** | Breaks transplantation symmetry |
| GWW single-point tap LDOS (min over Drum B) | **`44.5%`** relative L2 mismatch | Distinct interior eigenfunction amplitudes |

### Main Comparison — In-Distribution (`n = 144`) & Strict OOD (`n = 80`), $K = 32$ Modes

| Method | Split | $O(2)$-IoU ↑ | Chamfer ↓ | Mean Spec Err % ↓ | Max Spec Err % ↓ | Genus $\beta_1$ Acc ↑ | Latency (ms/drum) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `retrieval_knn` | ID | **0.922** | **0.0233** | 0.82% | 2.71% | **1.000** | 0.1 |
| `detnet` | ID | 0.902 | 0.0293 | 5.52% | 10.05% | 0.993 | 16.1 |
| `detnet_hf_refine` | ID | 0.917 | 0.0249 | **0.43%** | **1.36%** | 0.993 | 389.2 |
| `ot_cfm` (CFG 1.0) | ID | 0.866 | 0.0385 | 2.42% | 7.34% | **1.000** | 70.2 |
| `ot_cfm` (CFG 1.5) | ID | 0.874 | 0.0364 | 2.32% | 7.13% | **1.000** | 91.3 |
| **`hf_cfm` (ours)** | **ID** | 0.889 | 0.0328 | 0.54% | 1.74% | **1.000** | 516.0 |
| `retrieval_knn` | OOD | 0.649 | 0.0906 | 2.64% | 12.26% | 0.625 | 0.1 |
| `detnet` | OOD | **0.686** | 0.0842 | 10.99% | 26.91% | **0.675** | 1.0 |
| `detnet_hf_refine` | OOD | 0.675 | **0.0805** | 1.83% | 6.68% | **0.675** | 340.5 |
| `ot_cfm` (CFG 1.0) | OOD | 0.642 | 0.0900 | 4.88% | 19.22% | 0.500 | 45.0 |
| `ot_cfm` (CFG 1.5) | OOD | 0.633 | 0.0912 | 4.74% | 19.22% | 0.550 | 91.5 |
| **`hf_cfm` (ours)** | **OOD** | 0.649 | 0.0872 | **1.72%** | **6.64%** | 0.537 | 496.7 |

*(Analytical Weyl's law baseline at $K=32$ gives area MAE `0.191`, perimeter MAE `3.852` ID / `4.022` OOD—reflecting strong collinearity between $\lambda$ and $\sqrt{\lambda}$ at low finite mode counts.)*

<p align="center">
  <img src="assets/benchmark_and_pde.png" alt="ID vs OOD metrics and PDE solver convergence verification" width="100%">
</p>

<p align="center">
  <img src="assets/family_breakdown.png" alt="Per-family O(2)-IoU breakdown across 6 ID and 4 unseen OOD families" width="96%">
</p>

### Variable-$K$ Overtone Scaling & Harmonic Extrapolation
A single trained model evaluated with masked spectra ($K = 5, 8, 12, 16, 24, 32$); **Extrapolation %** measures the exact GFCK error on the *unobserved* higher modes $K+1 \dots 32$.

<p align="center">
  <img src="assets/overtone_scaling.png" alt="Overtone scaling law and harmonic extrapolation" width="96%">
</p>

---

## Limitations & Honest Failure Modes

- **No zero-shot topology extrapolation to genus 2.** Zero doubly-holed drums appear in training, and on OOD `two_hole` drums `HF-CFM` predicts 0 or 1 hole (`genus_acc = 0.00`).
- **Retrieval dominates dense ID single-sample IoU.** With 12,000 dense training shapes across 6 parametric families, `k-NN` achieves `0.922` IoU in `0.1 ms`—neural models add value on *amortized sharp generation*, *multimodal posterior sampling*, and *OOD spectral accuracy under Hellmann–Feynman guidance*.
- **Most spectral-error gain comes from the differentiable solver.** As shown by `detnet_hf_refine` (`5.52% → 0.43%` ID, `10.99% → 1.83%` OOD), exact Hellmann–Feynman refinement benefits any reasonable shape initializer.
- **Canonicalization discontinuities on near-symmetric shapes.** Third-moment sign alignment can jump across $D_2$ reflections for nearly symmetric drums, so evaluation always reports full $O(2)$-aligned metrics.
- **ID hole detection uses family priors.** `annulus_hole` is the only genus-1 ID family; while `100%` accuracy at $K=32$ is genuinely strong, part of the signal comes from cross-family spectral differences (and our collision study shows genus-1 vs. genus-0 spectra can still come within `1.1–1.8%`).
- **Re-entrant corner rate & resolution.** On `64×64` grids, GFCK carries `~2.2%` discretization bias on the disk (20 modes); sharp $270^\circ$ corners (L-shape, GWW) converge more slowly than smooth boundaries.

---

## Quickstart

```bash
git clone https://github.com/solomonriaz/kacflow.git
cd kacflow
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Verify PDE convergence, Hellmann-Feynman gradients (vs. FD), and GWW theorems
kacflow verify-pde

# Run full test suite (12 tests) and linter
pytest -v
ruff check src tests scripts

# Reproduce the entire pipeline (generate 14k drums -> train -> benchmark -> render figures)
python scripts/run_all.py

# Reconstruct a preset drum (after training)
kacflow reconstruct --preset annulus --overtones 32 --samples 4 --refine-iters 25
kacflow reconstruct --preset gww_a --overtones 32 --samples 8 --refine-iters 30
```

## Project Layout

```text
src/kacflow/
├── geometry.py   # 6 ID + 4 OOD families, GL_3(F_2)-derived GWW pair, SDF, E(2) gauge, O(2) metrics
├── spectral.py   # Analytic Bessel/rect/tri spectra, GFCK SPD solver, Hellmann-Feynman grad, P1/P2 FEM, Weyl
├── data.py       # Parallel dataset builder, variable-K Dataset, near-isospectral collision miner
├── models.py     # SpectralRetrieval, SpectralTransformerEncoder, DeterministicDrumNet, ConditionalFlowUNet
├── guidance.py   # Heun OT-CFM sampler, CFG, Hellmann-Feynman guided flow (HF-CFM), mode clustering
├── train.py      # Cosine LR, EMA weights, variable-K masking, CFG dropout
├── evaluate.py   # Reproducible benchmark suite (exact GFCK re-evaluation on every sample)
├── viz.py        # Publication-grade figures and animated flow trajectory GIF
└── cli.py        # `kacflow` command-line entrypoint
```

## References

- M. Kac, *"Can one hear the shape of a drum?"*, American Mathematical Monthly 73(4), 1966.
- C. Gordon, D. Webb, and S. Wolpert, *"Isospectral plane domains and surfaces via Riemannian orbifolds"*, Inventiones Mathematicae 110, 1992.
- P. Buser, J. Conway, P. Doyle, and K.-D. Semmler, *"Some planar isospectral domains"*, IMRN 1994.
- T. A. Driscoll, *"Eigenmodes of isospectral drums"*, SIAM Review 39(1), 1997.
- F. Gibou, R. P. Fedkiw, L.-T. Cheng, and M. Kang, *"A second-order-accurate symmetric discretization of the Poisson equation on irregular domains"*, JCP 176, 2002.
- Y. Lipman et al., *"Flow Matching for Generative Modeling"*, ICLR 2023.
- A. Tong et al., *"Improving and generalizing flow-based generative models with minibatch optimal transport"*, TMLR 2024.

## License

MIT — see [LICENSE](LICENSE).
