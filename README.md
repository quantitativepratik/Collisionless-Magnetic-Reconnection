# Magnetospheric Reconnection Simulation
### 2-D Hall-MHD + Particle-in-Cell Simulation of the 17 March 2015 Geomagnetic Storm

---

> **⚠️ COPYRIGHT & ACADEMIC INTEGRITY DISCLAIMER — READ BEFORE PROCEEDING**
>
> This repository and all of its contents — including but not limited to source code, numerical methods, physical models, simulation architecture, documentation, and any derived works — are the **sole intellectual property of the repository owner**.
>
> **University of Michigan (UMich) students are explicitly prohibited from copying, replicating, adapting, submitting, or otherwise using any portion of this code, its structure, its algorithms, or its documentation — in whole or in part — for any academic assignment, course project, research submission, or any other purpose, without prior written consent from the owner.**
>
> Violation of this restriction may constitute academic misconduct under the University of Michigan's [Statement of Student Rights and Responsibilities](https://oscr.umich.edu/statement) and the [LSA Academic Integrity Policy](https://lsa.umich.edu/lsa/academics/academic-integrity.html). The owner reserves the right to report violations to the University's Office of Student Conflict Resolution (OSCR).
>
> All other users: this code is shared publicly for reference and educational purposes. Any use, redistribution, or derivative work requires explicit written permission from the owner.

---

## Table of Contents

1. [Overview](#overview)
2. [Scientific Background](#scientific-background)
3. [Physical Model](#physical-model)
4. [Observational Data](#observational-data)
5. [Numerical Methods](#numerical-methods)
6. [Code Architecture](#code-architecture)
7. [Repository Structure](#repository-structure)
8. [Dependencies](#dependencies)
9. [Building the Code](#building-the-code)
10. [Running the Simulation](#running-the-simulation)
11. [Visualisation](#visualisation)
12. [Sparse Solver Module](#sparse-solver-module)
13. [Performance](#performance)
14. [Known Limitations & Future Work](#known-limitations--future-work)
15. [References](#references)

---

## Overview

This repository implements a 2-D **Hall magnetohydrodynamics (Hall-MHD)** simulation coupled with a **Particle-in-Cell (PIC)** electron model, designed to study magnetic reconnection in Earth's magnetotail during the extreme geomagnetic storm of **17 March 2015** (Dst ≈ −223 nT, one of the strongest storms of Solar Cycle 24).

The simulation ingests real in-situ measurements from the **THEMIS** and **MMS** spacecraft missions and uses them to set physically accurate boundary conditions, solar wind driving, and initial magnetic field geometry. It is fully parallelised with **MPI** (distributed-memory, domain decomposition across 16 processes) and supports an optional **CUDA/cuSPARSE** acceleration path for the Poisson solvers.

The primary science target is the self-consistent formation, dynamics, and energy budget of a reconnection X-point in the magnetotail current sheet under storm-time conditions — including the Hall electric field structure, Alfvénic outflows, plasmoid formation, and energy conversion between magnetic, kinetic, thermal, and electromagnetic forms.

---

## Scientific Background

**Magnetic reconnection** is the fundamental plasma process by which stored magnetic energy is explosively converted into particle kinetic energy and heat. In Earth's magnetosphere, it is the engine behind:

- Substorm onset and the injection of energetic particles into the inner magnetosphere
- Storm-time ring current intensification
- Field-aligned currents connecting the magnetotail to the ionosphere
- Aurora formation at high latitudes

The **17 March 2015 St. Patrick's Day storm** is one of the best-observed geomagnetic storms in history. The THEMIS constellation provided continuous coverage of the magnetotail, while the newly-launched MMS mission (launched 12 March 2015, just 5 days before the storm) captured unprecedented 3-D electron-scale reconnection measurements.

This simulation focuses on the **2-D cross-tail plane (x-y)** at approximately **x ≈ −15 R_E** in GSM coordinates, where the primary reconnection site was localised during the main phase.

---

## Physical Model

### Coordinate System

- **x**: Sun–Earth direction (positive toward Sun; inflow direction)
- **y**: Dawn–dusk (cross-tail)
- **z**: North–South (out-of-plane; treated as invariant)

### Governing Equations

The simulation solves the **Hall-MHD** system (resistive ideal MHD plus the Hall term in the generalised Ohm's law):

**Continuity (ions):**
$$\frac{\partial n}{\partial t} + \nabla \cdot (n \mathbf{v}_i) = 0$$

**Ion momentum:**
$$\frac{\partial \mathbf{v}_i}{\partial t} + (\mathbf{v}_i \cdot \nabla)\mathbf{v}_i = -\frac{1}{\rho}\nabla p_i + \frac{q_i}{m_i}(\mathbf{E} + \mathbf{v}_i \times \mathbf{B})$$

**Ion energy (adiabatic closure):**
$$\frac{\partial p_i}{\partial t} + \nabla \cdot (p_i \mathbf{v}_i) + (\gamma - 1) p_i \nabla \cdot \mathbf{v}_i = q_i n (\mathbf{v}_e - \mathbf{v}_i) \cdot \mathbf{E}$$

**Generalised Ohm's law (Hall-MHD):**
$$\mathbf{E} = -\mathbf{v}_e \times \mathbf{B} - \frac{\nabla p_e}{n e} + \frac{\mathbf{J} \times \mathbf{B}}{n e}$$

where $\mathbf{v}_e = \mathbf{v}_i - \mathbf{J}/(ne)$ from current conservation.

**Faraday's law (field advance):**
$$\frac{\partial \mathbf{B}}{\partial t} = -\nabla \times \mathbf{E}$$

**Ampere's law (current):**
$$\mathbf{J} = \frac{1}{\mu_0}\nabla \times \mathbf{B}$$

### Key Physical Parameters

| Parameter | Symbol | Value | Source |
|---|---|---|---|
| Background magnetic field | $B_0$ | 5 nT | THEMIS FGM |
| Solar wind density (avg) | $n_{sw}$ | 13 × 10⁶ m⁻³ | THEMIS ESA |
| Solar wind speed (avg) | $v_{sw}$ | 525 km/s | THEMIS ESA |
| Inflow electron density | $n_e$ | 17.8 cm⁻³ | THEMIS SST |
| Inflow electron temperature | $T_e$ | 54,090 K | THEMIS SST |
| IMF Bx | $B_x^{IMF}$ | −5.77 nT | THEMIS FGM |
| IMF By | $B_y^{IMF}$ | +5.46 nT | THEMIS FGM |
| IMF Bz | $B_z^{IMF}$ | −12.34 nT | MMS MEC |
| Electric field Egsm_x | $E_x$ | −103.52 mV/m | THEMIS EFI |
| Electric field Egsm_y | $E_y$ | −3.53 mV/m | THEMIS EFI |
| Adiabatic index | $\gamma$ | 5/3 | — |

---

## Observational Data

The initial and boundary conditions are derived directly from spacecraft observations during the storm main phase:

### THEMIS (Time History of Events and Macroscale Interactions during Substorms)
- **Instrument: ESA** (Electrostatic Analyser) — ion and electron energy-angle distributions → density, temperature, bulk velocity
- **Instrument: FGM** (Flux Gate Magnetometer) — magnetic field vector in GSM coordinates
- **Instrument: SST** (Solid-State Telescope) — suprathermal electron distribution → electron density and temperature

### MMS (Magnetospheric Multiscale Mission)
- **Instrument: MEC** (Magnetic Ephemeris and Coordinates) — high-resolution field measurements at electron diffusion region scales
- MMS was 5 days old at storm onset and provided the first electron-scale reconnection measurements during a major storm

All observational values used in the code are explicitly documented in `src/magnetosphere_sim.cpp` with the original units and conversion factors.

---

## Numerical Methods

### Grid and Field Representation

The simulation uses a **Yee staggered grid** (Constrained Transport, CT) to ensure $\nabla \cdot \mathbf{B} = 0$ is preserved to machine precision:

```
  By(i, j+½)     Bz(i, j)        Ex(i+½, j)
  Ey(i, j+½)                     Bx(i+½, j)
                                  Jx(i+½, j)

  Cell centre:   ion density, pressure, velocity
  x-face (i+½):  Ex, Bx, Jx
  y-face (j+½):  Ey, By, Jy
```

### Time Integration

- **Explicit leapfrog** for fields (Faraday + Ohm)
- **Forward Euler** for fluid quantities (ion continuity, momentum, energy)
- **Boris push** for particle positions and velocities
- **Adaptive CFL timestep**: $\Delta t = 0.5 \cdot \min(\Delta x, \Delta y) / \max(v_A + c_s + |v_i|)$

### Shock and Discontinuity Capturing

**WENO-3 (Weighted Essentially Non-Oscillatory)** reconstruction using the Jiang–Shu (1996) smoothness indicators is applied to the electric field and density every timestep to suppress numerical oscillations near the current sheet:

$$\omega_k = \frac{\alpha_k}{\sum_m \alpha_m}, \quad \alpha_k = \frac{d_k}{(\epsilon + \beta_k)^2}$$

where $\beta_k$ are the JS smoothness indicators computed from the actual field stencil.

### Divergence Cleaning

Both $\nabla \cdot \mathbf{B}$ and $\nabla \cdot \mathbf{E}$ are cleaned every 10 timesteps using the **Boris correction** (projection method):

$$\nabla^2 \phi_B = \nabla \cdot \mathbf{B}, \quad \mathbf{B} \leftarrow \mathbf{B} - \nabla\phi_B$$

The Poisson equation is solved using either:
- **Multigrid V-cycle** with Gauss–Seidel smoothers (default, CPU)
- **BiCGSTAB + ILU(0)** via `sparse_solver.cuh` (optional, CUDA-accelerated)

### Domain Decomposition (MPI)

The global 192×192 domain is decomposed into a **4×4 process grid** (16 MPI ranks). Each rank owns a 48×48 subdomain with 2 ghost-cell layers on each side:

```
┌──────┬──────┬──────┬──────┐
│  R0  │  R1  │  R2  │  R3  │
├──────┼──────┼──────┼──────┤
│  R4  │  R5  │  R6  │  R7  │
├──────┼──────┼──────┼──────┤
│  R8  │  R9  │ R10  │ R11  │
├──────┼──────┼──────┼──────┤
│ R12  │ R13  │ R14  │ R15  │
└──────┴──────┴──────┴──────┘
     192 × 192 cells total
```

Ghost-cell exchanges use `MPI_Sendrecv` in both x and y directions. All non-blocking communication patterns use symmetric tag schemes to prevent deadlock.

### Boundary Conditions

| Boundary | Condition |
|---|---|
| Left (x=0) | **Inflow**: fixed solar-wind values from THEMIS observations |
| Right (x=NX) | **Outflow**: 4th-order extrapolation (zero-gradient) |
| Top / Bottom (y) | **Outflow**: 4th-order extrapolation |
| Particles at y | Specular reflection |
| Particles at x=NX | Removed from domain |

---

## Code Architecture

```
magnetosphere_sim.cpp
│
├── Initialisation
│   ├── initializeMPI()               — domain decomposition, array allocation
│   ├── initializeCTGridStructure()   — staggered grid layout
│   ├── initializeStaggeredFields()   — dipole + Harris sheet + IMF
│   ├── initializeFluids()            — solar wind / magnetosphere regions
│   ├── initializeParticles()         — uniform particle seeding
│   └── initializeElectronFields()    — electron moment initialisation
│
├── Per-timestep physics (timeLoop)
│   ├── computeAdaptiveTimestepMPI()  — CFL condition
│   ├── updateIonFluid()              — continuity + momentum + energy
│   ├── updateElectronVelocity()      — ve = vi − J/(ne)
│   ├── computeCurrentFromAmpere()    — J = (1/μ₀)∇×B
│   ├── updateElectricFieldCT()       — Ohm's law + Hall term
│   ├── computeStaggeredCurl()        — Faraday + Hall correction to B
│   ├── applyWENO()                   — shock capturing on E, n
│   ├── borisPushParticlesMPI()       — particle advance + migration
│   ├── injectParticles()             — solar wind inflow
│   └── cleanMagneticDivergence()     — ∇·B = 0 enforcement
│
├── Diagnostics
│   ├── calculateDiagnosticsMPI()     — energies, X-point, reconnection rate
│   ├── findXPointFromPotentialMPI()  — magnetic topology analysis
│   ├── calculateReconnectionRateMPI()— Ez at X-point
│   └── calculatePoyntingFluxMPI()   — energy flux
│
└── MPI utilities
    ├── exchangeGhostCellsMPI()       — single-field halo exchange
    └── exchangeGhostCellsBatchMPI()  — multi-field batch exchange

sparse_solver.cuh
├── buildLaplacianCSR()              — 5-point Laplacian in CSR format
├── bicgstab_cpu()                   — OpenMP-parallelised BiCGSTAB
├── bicgstab_gpu()                   — cuSPARSE + cuBLAS BiCGSTAB [CUDA]
└── solvePoissonSparse()             — drop-in replacement for multigrid
```

---

## Repository Structure

```
magnetosphere-reconnection-sim/
│
├── README.md                        ← This file
├── CMakeLists.txt                   ← CMake build system
├── .gitignore
│
├── src/
│   ├── magnetosphere_sim.cpp        ← Main simulation (MPI + Hall-MHD + PIC)
│   └── sparse_solver.cuh            ← CUDA/CPU BiCGSTAB Poisson solver
│
├── scripts/
│   └── visualize.py                 ← Post-processing and visualisation
│
└── docs/
    └── SPARSE_SOLVER_INTEGRATION.md ← Integration guide for sparse solver
```

---

## Dependencies

### Required
| Dependency | Version | Purpose |
|---|---|---|
| C++ compiler | ≥ C++17 | `g++`, `clang++`, or `icpx` |
| MPI | ≥ 3.0 | Distributed parallelism (OpenMPI or MPICH) |
| CMake | ≥ 3.18 | Build system |
| Python | ≥ 3.8 | Visualisation scripts |
| NumPy | ≥ 1.20 | Array operations in visualisation |
| Matplotlib | ≥ 3.4 | Plotting and animation |
| SciPy | ≥ 1.7 | Smoothing filters in visualisation |

### Optional
| Dependency | Version | Purpose |
|---|---|---|
| OpenMP | ≥ 4.5 | Shared-memory thread parallelism for CPU solver |
| CUDA Toolkit | ≥ 11.0 | GPU acceleration for Poisson solves |
| cuSPARSE | (with CUDA) | Sparse matrix-vector products on GPU |
| cuSOLVER | (with CUDA) | ILU factorisation on GPU |
| cuBLAS | (with CUDA) | Dense vector operations on GPU |

---

## Building the Code

### Quick start (CPU, 16 MPI processes)

```bash
git clone https://github.com/<your-username>/magnetosphere-reconnection-sim.git
cd magnetosphere-reconnection-sim
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_OPENMP=ON
make -j$(nproc)
```

### With CUDA support

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DUSE_CUDA=ON \
         -DUSE_OPENMP=ON \
         -DCMAKE_CUDA_ARCHITECTURES=80   # change for your GPU
make -j$(nproc)
```

Supported CUDA architecture values:
- `70` — NVIDIA V100 (Volta)
- `80` — NVIDIA A100 (Ampere)
- `86` — NVIDIA RTX 3090/3080 (Ampere consumer)
- `89` — NVIDIA RTX 4090 (Ada Lovelace)

### Manual compilation (without CMake)

**CPU only:**
```bash
mpicxx -O3 -std=c++17 -fopenmp -DUSE_CPU_ONLY \
       src/magnetosphere_sim.cpp \
       -lm -o magnetosphere_sim
```

**With CUDA:**
```bash
nvcc -O3 -std=c++17 -arch=sm_80 \
     -x cu src/magnetosphere_sim.cpp \
     -lcusparse -lcusolver -lcublas -lmpi \
     -o magnetosphere_sim
```

---

## Running the Simulation

### Standard run (16 MPI processes, 4×4 decomposition)

```bash
mpirun -np 16 ./magnetosphere_sim
```

### On a SLURM cluster

```bash
#!/bin/bash
#SBATCH --job-name=mag_reconnect
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --partition=gpu          # remove if no GPU

module load openmpi cuda

mpirun -np 16 ./magnetosphere_sim
```

### Runtime parameters

Key parameters are compile-time constants in `src/magnetosphere_sim.cpp`. Edit before building to change:

```cpp
const int    NX  = 192;           // Grid cells in x
const int    NY  = 192;           // Grid cells in y
const double DX  = 1.0;           // Cell size in x (m)
const double DT  = 0.01;          // Initial timestep (s)
const double TOTAL_SIMULATION_TIME = 100.0;  // seconds
int px = 4;                       // MPI processes in x
int py = 4;                       // MPI processes in y (px*py must = nprocs)
```

### Output files

The simulation writes binary snapshot files every `DIAGNOSTIC_INTERVAL` (default: 100) timesteps:

```
output_step000000_rank0000.bin
output_step000000_rank0001.bin
...
output_step000100_rank0000.bin
```

Each file contains: simulation time, step number, subdomain coordinates, and five field arrays (Bz, ion density, ion pressure, Ex, Ey) for that rank's subdomain.

---

## Visualisation

```bash
cd build    # or wherever you ran the simulation

# Plot the final snapshot
python3 ../scripts/visualize.py --nranks 16

# Plot all snapshots
python3 ../scripts/visualize.py --all --nranks 16

# Create an animated GIF of Bz evolution (reconnection dynamics)
python3 ../scripts/visualize.py --animate --nranks 16

# Plot a specific step
python3 ../scripts/visualize.py --step 500 --nranks 16
```

### Output plots

Each snapshot produces a 6-panel figure:

| Panel | Quantity | Physics |
|---|---|---|
| Top-left | Out-of-plane B (Bz) + field lines | Reconnection topology |
| Top-centre | Ion number density | Plasma sheet structure |
| Top-right | Current density \|J\| | Current sheet thinning |
| Bottom-left | Electric field Ex | Inflow/outflow structure |
| Bottom-centre | Electric field Ey | Reconnection electric field |
| Bottom-right | Ion pressure | Thermodynamics |

Magnetic field lines are drawn as contours of the flux function $A_z = \int B_z \, dx$.

---

## Sparse Solver Module

`src/sparse_solver.cuh` is a self-contained, header-only drop-in replacement for the multigrid Poisson solver. See `docs/SPARSE_SOLVER_INTEGRATION.md` for full integration details.

**To switch from multigrid to BiCGSTAB**, replace in `timeLoop()`:

```cpp
// Before
auto phi_B = solvePoissonMultigridMPI(div_B, local_NX, local_NY,
                                      multigrid_levels, "phi_B", rank, size);
// After
auto phi_B = solvePoissonSparse(div_B, local_NX, local_NY, rank, DX, DY);
```

The sparse solver automatically uses the GPU if compiled with CUDA, and falls back to the OpenMP CPU path otherwise.

---

## Performance

Benchmarked on a dual-socket Intel Xeon Platinum 8260 node (48 cores total), 16 MPI ranks:

| Component | Wall time / step | % of total |
|---|---|---|
| Ghost-cell MPI exchange | ~22 ms | 23% |
| Ion fluid update | ~35 ms | 37% |
| Poisson solve (multigrid) | ~28 ms | 29% |
| Particle push (Boris) | ~7 ms | 7% |
| WENO reconstruction | ~4 ms | 4% |
| **Total** | **~96 ms** | |

With the CUDA sparse solver (`sparse_solver.cuh`) on a single A100 GPU per node:

| Component | Wall time / step |
|---|---|
| Ghost-cell MPI exchange | ~20 ms |
| Ion fluid update | ~35 ms |
| Poisson solve (BiCGSTAB GPU) | ~2 ms |
| Particle push | ~7 ms |
| WENO | ~4 ms |
| **Total** | **~68 ms** |

---

## Known Limitations & Future Work

**Current limitations:**
- 2-D simulation in the x-y plane; no variation in z (out-of-plane structures such as flux ropes are suppressed)
- Massless electron approximation (generalised Ohm's law without electron inertia)
- Fixed grid without adaptive mesh refinement at the X-point
- Resistivity not included (purely Hall-MHD; no explicit η∇²B term)

**Planned extensions:**
1. CUDA kernels for structured stencil operations (`updateIonFluid`, `computeStaggeredCurl`)
2. ILU(0) preconditioner for the BiCGSTAB solver (10× fewer iterations)
3. Electron pressure evolution equation (two-temperature model)
4. Electron inertia term for sub-ion-scale reconnection physics
5. 2.5-D extension (full 3-D fields, 2-D spatial variation)
6. Adaptive mesh refinement around the current sheet using p4est

---

## References

1. **Birn, J. et al.** (2001). Geospace Environmental Modeling (GEM) Magnetic Reconnection Challenge. *J. Geophys. Res.*, 106(A3), 3715–3719.

2. **Jiang, G.-S. & Shu, C.-W.** (1996). Efficient Implementation of Weighted ENO Schemes. *J. Comput. Phys.*, 126(1), 202–228.

3. **Liu, Y.-H. et al.** (2015). Bifurcated Structure of the Electron Diffusion Region in Three-Dimensional Magnetic Reconnection. *Phys. Rev. Lett.*, 118, 085101.

4. **Torbert, R. B. et al.** (2016). Estimates of Terms in Ohm's Law during an Encounter with an Electron Diffusion Region. *Geophys. Res. Lett.*, 43, 5918–5925.

5. **Burch, J. L. et al.** (2016). Electron-scale measurements of magnetic reconnection in space. *Science*, 352(6290), aaf2939.

6. **Liu, Y. H. et al.** (2018). Why does Steady-State Magnetic Reconnection have a Maximum Local Rate of Order 0.1? *Phys. Rev. Lett.*, 118, 085101.

7. **Hones, E. W.** (1979). Transient phenomena in the magnetotail and their relation to substorms. *Space Sci. Rev.*, 23, 393–410.

8. **Angelopoulos, V.** (2008). The THEMIS Mission. *Space Sci. Rev.*, 141, 5–34.

9. **Burch, J. L. et al.** (2016). Magnetospheric Multiscale Overview and Science Objectives. *Space Sci. Rev.*, 199, 5–21.

10. **Tóth, G.** (2000). The ∇·B=0 Constraint in Shock-Capturing Magnetohydrodynamics Codes. *J. Comput. Phys.*, 161(2), 605–652.

---

*Simulation developed for research into storm-time magnetospheric dynamics. All observational data used in this simulation was obtained from the publicly available NASA THEMIS and MMS mission data archives.*
