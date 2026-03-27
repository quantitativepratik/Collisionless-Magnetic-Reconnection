#!/usr/bin/env python3
"""
visualize.py  –  Post-processing & visualisation for magnetosphere_sim

Usage:
    python3 visualize.py [--step STEP] [--animate] [--outdir DIR]

The script reads the binary .bin files written by magnetosphere_sim
and produces:
    1.  Snapshot plots (Bz, ion density, current density |J|, E×B drift)
    2.  An energy time-series plot
    3.  An animation of Bz + magnetic field-lines (if --animate given)

Requirements:
    pip install numpy matplotlib scipy

File format (see writeFieldsBinary in the C++ code):
    Header (bytes):
        double  t, step         (2 × 8 bytes)
        int     sx, sy, nx, ny  (4 × 4 bytes)
    Data (5 fields, each nx×ny doubles, row-major):
        Bz, ion_density, ion_pressure, Ex_centred, Ey_centred
"""

import os, sys, glob, struct, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive; change to "TkAgg" for live display
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.ndimage import gaussian_filter

# ── constants (must match C++) ───────────────────────────────────────────────
NX, NY      = 192, 192
DX, DY      = 1000.0, 1000.0   # m
MU_0        = 4e-7 * np.pi
N_FIELDS    = 5                 # Bz, n, p, Ex, Ey
FIELD_NAMES = ["Bz [nT]", "n [m⁻³]", "P [Pa]", "Ex [mV/m]", "Ey [mV/m]"]
FIELD_SCALE = [1e9, 1.0, 1.0, 1e3, 1e3]   # conversion to display units


# ── I/O helpers ──────────────────────────────────────────────────────────────
def read_step(step, n_ranks=16, px=4, py=4):
    """Assemble all rank tiles for a given step into full-domain arrays."""
    full = {k: np.zeros((NX, NY)) for k in FIELD_NAMES}
    sub_NX = NX // px
    sub_NY = NY // py

    t_val = None
    for rank in range(n_ranks):
        fname = f"output_step{step:06d}_rank{rank:04d}.bin"
        if not os.path.exists(fname):
            continue
        with open(fname, "rb") as f:
            # Header
            t_step = struct.unpack("2d", f.read(16))
            sx, sy, nx, ny = struct.unpack("4i", f.read(16))
            if t_val is None:
                t_val = t_step[0]
            # Read N_FIELDS × nx×ny doubles
            count = N_FIELDS * nx * ny
            raw   = np.frombuffer(f.read(count * 8), dtype=np.float64)
            data  = raw.reshape(N_FIELDS, nx, ny)

        for k, name in enumerate(FIELD_NAMES):
            full[name][sx:sx+nx, sy:sy+ny] = data[k]

    return t_val, full


def gather_steps(outdir="."):
    """Return sorted list of available step indices."""
    files = glob.glob(os.path.join(outdir, "output_step*_rank0000.bin"))
    steps = sorted([int(os.path.basename(f).split("_")[1].replace("step",""))
                    for f in files])
    return steps


# ── magnetic field-line helper ────────────────────────────────────────────────
def compute_fieldlines(Bz, Ex, Ey, n_lines=20):
    """
    Compute approximate in-plane field lines from the vector potential Az.
    In 2-D, the field lines of (Ex, Ey) are contours of the stream-function.
    Here we integrate ∇×B to get a proxy flux function ψ(x,y) such that
    Bx = ∂ψ/∂y, By = -∂ψ/∂x  for the out-of-plane component (Bz acts as
    the 2-D reconnection field).

    For visualisation we simply return Bz itself as the flux function since
    in a 2-D x-y geometry the contours of Az = ∫Bz dx are the field lines.
    """
    # Integrating Bz along x gives Az (flux function)
    Az = np.cumsum(Bz * DX, axis=0)
    return Az


# ── single-snapshot plot ──────────────────────────────────────────────────────
def plot_snapshot(step, data, t, out_prefix="snap"):
    Bz = data["Bz [nT]"]        # already in nT (scaled below)
    n  = data["n [m⁻³]"]
    p  = data["P [Pa]"]
    Ex = data["Ex [mV/m]"]
    Ey = data["Ey [mV/m]"]

    # Derived quantities
    Bz_nT    = Bz * 1e9
    n_cm3    = n  * 1e-6          # → cm⁻³
    Ex_mV    = Ex * 1e3
    Ey_mV    = Ey * 1e3
    # Current density proxy: |J| ∝ |∇×B| ≈ (finite diff of Bz)
    dBz_dy   = np.gradient(Bz, DY, axis=1)
    dBz_dx   = np.gradient(Bz, DX, axis=0)
    J_proxy  = np.sqrt(dBz_dx**2 + dBz_dy**2) / (MU_0 + 1e-40) * 1e9  # nA/m²

    # Magnetic flux function (field lines)
    Az = compute_fieldlines(Bz, Ex, Ey)

    x = np.arange(NX) * DX * 1e-3   # km
    y = np.arange(NY) * DY * 1e-3

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Magnetosphere reconnection – step {step}, t = {t:.2f} s",
                 fontsize=14, fontweight="bold")

    def pcolor(ax, field, cmap, label, vmin=None, vmax=None, log=False):
        if log:
            norm = mcolors.LogNorm(vmin=max(field.min(), 1e-40),
                                   vmax=field.max())
        else:
            vmax = vmax or np.percentile(np.abs(field), 99.5)
            vmin = vmin if vmin is not None else -vmax
            norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax) \
                   if (vmin < 0 < vmax) else None
        im = ax.pcolormesh(y, x, field, cmap=cmap, norm=norm,
                           shading="auto", rasterized=True)
        plt.colorbar(im, ax=ax, pad=0.02, fraction=0.046, label=label)
        ax.set_xlabel("Y [km]"); ax.set_ylabel("X [km]")
        return im

    # 1. Bz (reconnection field)
    ax = axes[0, 0]
    pcolor(ax, Bz_nT, "RdBu_r", "Bz [nT]")
    lvls = np.linspace(Az.min(), Az.max(), 30)
    ax.contour(y, x, Az, levels=lvls, colors="k", linewidths=0.5, alpha=0.6)
    ax.set_title("Out-of-plane B  +  field lines")

    # 2. Ion density
    ax = axes[0, 1]
    pcolor(ax, n_cm3, "plasma", "n [cm⁻³]", vmin=0, vmax=n_cm3.max())
    ax.set_title("Ion number density")

    # 3. Current density |J|
    ax = axes[0, 2]
    pcolor(ax, J_proxy, "hot_r", "|J| [nA/m²]", vmin=0, vmax=J_proxy.max())
    ax.set_title("Current density magnitude")

    # 4. Ex
    ax = axes[1, 0]
    pcolor(ax, Ex_mV, "seismic", "Ex [mV/m]")
    ax.set_title("Electric field Ex")

    # 5. Ey
    ax = axes[1, 1]
    pcolor(ax, Ey_mV, "seismic", "Ey [mV/m]")
    ax.set_title("Electric field Ey")

    # 6. Ion pressure
    ax = axes[1, 2]
    p_smooth = gaussian_filter(p, sigma=1)
    pcolor(ax, p_smooth, "inferno", "P [Pa]", vmin=0, vmax=p.max())
    ax.set_title("Ion pressure")

    plt.tight_layout()
    fname = f"{out_prefix}_step{step:06d}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")
    return fname


# ── energy time-series ────────────────────────────────────────────────────────
def plot_energy_series(outdir="."):
    """
    Reads a simple text file 'energy_history.txt' if present, or re-constructs
    total field energy from snapshots.
    """
    steps = gather_steps(outdir)
    if not steps:
        print("No output files found in", outdir)
        return

    E_total = []
    E_mag   = []
    times   = []

    for s in steps:
        t, data = read_step(s)
        if t is None:
            continue
        Bz = data["Bz [nT]"]
        Ex = data["Ex [mV/m]"] * 1e-3
        Ey = data["Ey [mV/m]"] * 1e-3

        Eb  = 0.5 / MU_0 * np.sum(Bz**2) * DX * DY
        Ee  = 0.5 * 8.85e-12 * np.sum(Ex**2 + Ey**2) * DX * DY
        E_total.append(Eb + Ee)
        E_mag  .append(Eb)
        times  .append(t)

    times   = np.array(times)
    E_total = np.array(E_total)
    E_mag   = np.array(E_mag)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(times, E_total * 1e-12, "k-",  lw=2, label="Total EM energy")
    ax.plot(times, E_mag   * 1e-12, "b--", lw=1.5, label="Magnetic energy")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Energy [TJ]")
    ax.set_title("Electromagnetic energy evolution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fname = "energy_timeseries.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")


# ── animation ─────────────────────────────────────────────────────────────────
def make_animation(steps, n_ranks=16, out="animation.gif", fps=5):
    fig, ax = plt.subplots(figsize=(8, 7))

    t0, d0 = read_step(steps[0], n_ranks)
    Bz0    = d0["Bz [nT]"] * 1e9
    Az0    = compute_fieldlines(d0["Bz [nT]"], None, None)
    x      = np.arange(NX) * DX * 1e-3
    y      = np.arange(NY) * DY * 1e-3
    vmax   = np.percentile(np.abs(Bz0), 99)

    im = ax.pcolormesh(y, x, Bz0, cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, shading="auto")
    cbar = plt.colorbar(im, ax=ax, label="Bz [nT]")
    lvls = np.linspace(Az0.min(), Az0.max(), 25)
    ct   = [ax.contour(y, x, Az0, levels=lvls, colors="k",
                       linewidths=0.4, alpha=0.7)]
    title = ax.set_title(f"t = {t0:.2f} s")
    ax.set_xlabel("Y [km]"); ax.set_ylabel("X [km]")

    def update(i):
        t, d = read_step(steps[i], n_ranks)
        Bz = d["Bz [nT]"] * 1e9
        Az = compute_fieldlines(d["Bz [nT]"], None, None)
        im.set_array(Bz.ravel())
        for c in ct[0].collections:
            c.remove()
        lvls_new = np.linspace(Az.min(), Az.max(), 25)
        ct[0] = ax.contour(y, x, Az, levels=lvls_new, colors="k",
                           linewidths=0.4, alpha=0.7)
        title.set_text(f"t = {t:.2f} s  |  step {steps[i]}")
        return [im]

    ani = FuncAnimation(fig, update, frames=len(steps),
                        interval=200, blit=False)
    ani.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"  Saved animation: {out}")


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Visualise magnetosphere_sim output")
    parser.add_argument("--step",    type=int,   default=None,
                        help="Specific step to plot (default: last available)")
    parser.add_argument("--all",     action="store_true",
                        help="Plot all available steps")
    parser.add_argument("--animate", action="store_true",
                        help="Create a GIF animation of Bz evolution")
    parser.add_argument("--outdir",  type=str,   default=".",
                        help="Directory containing .bin output files")
    parser.add_argument("--nranks",  type=int,   default=16,
                        help="Total number of MPI ranks")
    parser.add_argument("--px",      type=int,   default=4)
    parser.add_argument("--py",      type=int,   default=4)
    args = parser.parse_args()

    os.chdir(args.outdir)
    steps = gather_steps(".")

    if not steps:
        print("ERROR: No output_step*.bin files found in", args.outdir)
        sys.exit(1)

    print(f"Found {len(steps)} output step(s): {steps[0]} … {steps[-1]}")

    # Energy time-series (always)
    print("Building energy time-series …")
    plot_energy_series(".")

    # Snapshots
    if args.all:
        print(f"Plotting all {len(steps)} steps …")
        for s in steps:
            t, data = read_step(s, args.nranks, args.px, args.py)
            if data is not None:
                plot_snapshot(s, data, t)
    else:
        s = args.step if args.step is not None else steps[-1]
        print(f"Plotting step {s} …")
        t, data = read_step(s, args.nranks, args.px, args.py)
        if data is not None:
            plot_snapshot(s, data, t)
        else:
            print(f"  Step {s} not found.")

    # Animation
    if args.animate and len(steps) > 1:
        print("Building animation …")
        make_animation(steps, n_ranks=args.nranks)

    print("Done.")


if __name__ == "__main__":
    main()
