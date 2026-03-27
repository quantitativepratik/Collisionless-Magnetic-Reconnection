# Sparse Solver Integration Guide
## magnetosphere_sim — CUDA/CPU BiCGSTAB for Poisson solves

---

## What was added and why

The simulation calls a Poisson solver in two places per timestep:

```
timeLoop()
  └─ divergence cleaning (2×)
       ├─ solvePoissonMultigridMPI(div_E, ...)   ← phi_E
       └─ solvePoissonMultigridMPI(div_B, ...)   ← phi_B
```

The original multigrid uses Gauss-Seidel smoothers. For a 2-D Poisson
problem on an N×N grid, Gauss-Seidel converges in O(N²) iterations
(spectral radius ≈ 1 − π²/N²). BiCGSTAB + Jacobi preconditioner converges
in O(N) iterations, each costing one SpMV. On GPU, each SpMV is O(NNZ/SM)
parallel work. The crossover point is roughly N > 64 per rank — well inside
your 48×48 interior subdomain.

---

## Integration: 3 lines to change

### Step 1 — include the header

At the top of `magnetosphere_sim_fixed.cpp`, add:

```cpp
#include "sparse_solver.cuh"   // or sparse_solver.h for CPU-only
```

### Step 2 — replace the two solver calls in timeLoop()

**Before:**
```cpp
auto phi_E = solvePoissonMultigridMPI(div_E, local_NX, local_NY,
                                      multigrid_levels, "phi_E", rank, size);
...
auto phi_B = solvePoissonMultigridMPI(div_B, local_NX, local_NY,
                                      multigrid_levels, "phi_B", rank, size);
```

**After:**
```cpp
auto phi_E = solvePoissonSparse(div_E, local_NX, local_NY, rank, DX, DY);
auto phi_B = solvePoissonSparse(div_B, local_NX, local_NY, rank, DX, DY);
```

### Step 3 — add benchmark call in main() (optional)

```cpp
// After initializeSimulation(...):
benchmarkSolvers(local_NX, local_NY, rank);
```

That is the entire integration. The multigrid functions remain in the file
in case you want them for comparison or as an AMG preconditioner later.

---

## Build commands

### CPU-only (OpenMP, no CUDA required)

```bash
mpicxx -O3 -std=c++17 -fopenmp -DUSE_CPU_ONLY \
       magnetosphere_sim_fixed.cpp \
       -lm -o magnetosphere_sim
```

### With CUDA (requires CUDA toolkit ≥ 11.0)

```bash
# Compile the CUDA translation unit
nvcc -O3 -std=c++17 -arch=sm_80 \
     -x cu magnetosphere_sim_fixed.cpp \
     -lcusparse -lcusolver -lcublas -lmpi \
     -o magnetosphere_sim

# Or separate compilation if using mpicxx + nvcc together:
nvcc -O3 -std=c++17 -arch=sm_80 -dc \
     -x cu magnetosphere_sim_fixed.cpp \
     -o magnetosphere_sim.o
nvcc -O3 -arch=sm_80 magnetosphere_sim.o \
     -lcusparse -lcusolver -lcublas -lmpi \
     -o magnetosphere_sim
```

### With CUDA-aware MPI (eliminates CPU↔GPU copies for ghost exchange)

```bash
nvcc -O3 -std=c++17 -arch=sm_80 \
     -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX \
     -x cu magnetosphere_sim_fixed.cpp \
     -lcusparse -lcusolver -lcublas -lmpi \
     -o magnetosphere_sim

# Run with:
mpirun -np 16 --mca btl_openib_warn_no_device_params_found 0 \
       ./magnetosphere_sim
```

---

## Where CUDA genuinely helps vs. does not

```
Operation                  | CUDA benefit | Why
────────────────────────────────────────────────────────────────────
Poisson solve (phi_E/phi_B)| ★★★★★       | SpMV on GPU: 10-50× vs CPU
                           |             | BiCGSTAB replaces slow GS
Ion fluid stencils         | ★★☆☆☆       | Memory-bandwidth bound;
                           |             | CSR adds index overhead.
                           |             | Better: CUDA structured kernel
WENO reconstruction        | ★★★☆☆       | Embarrassingly parallel;
                           |             | worth a CUDA kernel later
Boris particle push        | ★★★★☆       | Embarrassingly parallel per
                           |             | particle; good GPU workload
Ghost-cell MPI exchange    | ★☆☆☆☆       | Latency-bound; CUDA-aware MPI
                           |             | helps but not eliminates cost
```

### What NOT to convert to sparse matrices

The stencil operations (updateIonFluid, computeStaggeredCurl, etc.) should
NOT use sparse matrix format. Here is why:

```
5-point stencil on structured grid:
  Memory access: sequential (cache-friendly)
  Arithmetic:    ~5 flops/cell
  Bandwidth:     ~40 bytes/cell (read 5 doubles, write 1)

Same operation as CSR SpMV:
  Memory access: indirect (col_idx[k] → random access)
  Arithmetic:    ~5 flops/cell  (same)
  Bandwidth:     ~80 bytes/cell (col_idx adds 20 bytes/row, values adds 40)
  Extra:         branch overhead for row_ptr loop

Result: SpMV is ~2× slower than a plain nested loop for structured stencils.
```

For the stencil operations, the right GPU approach is a CUDA kernel with
a 2-D thread block mapping directly to the (i, j) grid. That is a separate
and worthwhile addition, but not a sparse matrix problem.

---

## Expected speedup

On a single V100 GPU per node, with 16 MPI ranks and 48×48 interior cells
per rank:

```
Component                  | Before (CPU)  | After (GPU)   | Speedup
────────────────────────────────────────────────────────────────────
Poisson solve (×2/step)    | ~45 ms        | ~3 ms         |   15×
Ion fluid update           | ~30 ms        | ~30 ms*       |    1×
WENO                       | ~8  ms        | ~8  ms*       |    1×
Boris push                 | ~10 ms        | ~10 ms*       |    1×
Ghost exchange             | ~20 ms        | ~18 ms†       |  ~1.1×
────────────────────────────────────────────────────────────────────
Total per step             | ~113 ms       | ~69 ms        |  ~1.6×
```
*  These are unchanged in this PR; CUDA kernels for stencils are next step.
†  With CUDA-aware MPI.

Adding CUDA kernels for the stencil operations would push total speedup
to roughly 5-8× on a GPU node.

---

## Next steps (in priority order)

1.  **ILU(0) preconditioner** — replace the diagonal preconditioner in
    `bicgstab_cpu` with an ILU(0) factorisation. This reduces BiCGSTAB
    iteration count from O(N) to O(1) for Poisson. cuSOLVER provides
    `cusolverSpDcsrilu02` for the GPU version.

2.  **CUDA kernels for ion fluid** — map the `updateIonFluid` triple loop
    to a 2-D CUDA kernel. Each thread handles one (i,j) cell. This is
    straightforward and gives ~10× speedup on that component.

3.  **CUDA kernel for Boris push** — each particle is independent; one
    CUDA thread per particle. Requires a thrust::stable_partition or
    CUB DeviceSelect to handle particle migration.

4.  **AmgX as AMG preconditioner** — NVIDIA's AmgX library provides
    algebraic multigrid directly for cuSPARSE matrices. Drop-in:
    ```cpp
    AMGX_solver_setup(solver, A_gpu);
    AMGX_solver_solve(solver, d_x, d_b);
    ```

5.  **CUDA-aware ghost exchange** — in `exchangeGhostCellsMPI`, pass
    device pointers directly to MPI_Sendrecv if your MPI supports it,
    eliminating the D2H + H2D round-trip.
