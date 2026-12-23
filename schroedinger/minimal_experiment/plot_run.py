import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np

import problem

# plots of one run (python plot_run.py DEG EPS N; start time: env MINI_T0): |u_n|^2 with the packet centers, the reference |u_ref|^2 (the FD
# reference problem.fd_solution once both grids are cached, else the exact wall-free solution, valid until t ~ 1.2) and |u_n - u_ref|^2
# at t = 0, 0.5, 1, 1.4, 1.7, 2 -> plots/solution_deg<DEG>_N<N>_eps<EPS>.png; all packet parameters (Re and Im) over
# time -> plots/parameters_deg<DEG>_N<N>_eps<EPS>.png
deg, eps, N = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
os.environ["MINI_DEG"] = str(deg)
import gauss_packets as g  # noqa: E402 (the degree is read at import)

t0 = problem.T0
run = pickle.load(open(os.path.join(problem.run_folder(deg), f"N{N}_eps{eps:g}.pickle"), "rb"))
frames = run["frames"]
n = len(frames) - 1


def frame_at(t):
    return frames[int(round((t - t0) / g.FRAME_DT))]


name = (f"deg{deg}_N{N}_eps{eps:g}" + (f"_t0{t0:g}" if t0 else "") + ("" if problem.LAYOUT == "grid" else f"_{problem.LAYOUT}")
        + (f"_init_{problem.INIT}" if problem.INIT else "") + ("" if problem.RECOMPUTE == 2 else f"_rec{problem.RECOMPUTE}")
        + ("" if problem.GN_STEPS == 5 else f"_gn{problem.GN_STEPS}"))
title = (rf"semiclassical {problem.GEOMETRY} ($\delta = {problem.DELTA:g}$, $V = x^2/2$): {g.K_MAX} Gaussians $\times$ polynomials of degree "
         rf"{deg}, $N = {N}$, $\varepsilon = {eps:g}$" + (rf", start at $t_0 = {t0:g}$" + (f" (fit {problem.INIT})" if problem.INIT else " (exact state)") if t0 else ""))
os.makedirs(problem.PLOTS, exist_ok=True)


def centers(w):
    # centers of the moduli of the Gaussians (physical), per packet (K, 2)
    W = np.asarray(w).reshape(g.K_MAX, g.P_PACKET)
    a, b = W[:, 0:2], W[:, 2:4]
    re_p = W[:, g.N_REAL:g.N_REAL + 2]
    return b + re_p / (2 * (a ** 2 + g.RHO)) + np.array([g.CX, 0.0])


# ---------------------------------------------------------------- solution
H = 0.025
if problem.GEOMETRY == "wall":
    x0, x1, y0, y1 = problem.FD_BOX
    gx, gy = np.arange(x0, x1 + H / 2, H), np.arange(y0, y1 + H / 2, H)
    ref_label, ref_at = r"$u_{\rm exact}$ (ghost)", None
elif all(os.path.exists(f) for f in problem.fd_files()):
    gx, gy, refs, _ = problem.fd_solution()
    gx, gy, refs = gx[::2], gy[::2], [r[::2, ::2] for r in refs]
    H = gx[1] - gx[0]
    ref_label, ref_at = r"$u_{\rm FD}$", (lambda t: refs[int(round(t * 10))])
else:
    x0, x1, y0, y1 = problem.FD_BOX
    gx, gy = np.arange(x0, x1 + H / 2, H), np.arange(y0, y1 + H / 2, H)
    ref_label, ref_at = r"$u_{\rm exact}$ (no walls)", None
X, Y = np.meshgrid(gx, gy, indexing="ij")
mask = problem.inside(X, Y)
pts = np.stack([X.ravel(), Y.ravel()])
if ref_at is None:
    ref_at = lambda t: np.where(mask, (problem.exact_wall if problem.GEOMETRY == "wall" else problem.exact_free)(X, Y, t), 0)  # noqa: E731
shown = [0.0, 0.5, 1.0, 1.4, 1.7, 2.0] if t0 == 0 else [t0, 1.3, 1.4, 1.6, 1.8, 2.0]
fig, axes = plt.subplots(3, len(shown), figsize=(4.2 * len(shown), 11), sharex=True, sharey=True)
for j, t in enumerate(shown):
    f = frame_at(t)
    ok = np.all(np.isfinite(f))
    u = np.where(mask, g.evaluate(f, pts).reshape(X.shape), 0) if ok else np.full(X.shape, np.nan)
    r = ref_at(t)
    vmax = np.nanmax(np.abs(r) ** 2)
    err = np.sqrt(np.nansum(np.abs(u - r) ** 2)) * H
    for i, (v, label, style) in enumerate([
            (np.abs(u) ** 2, rf"$|u_n|^2$, $t = {t:g}$" + ("" if ok else " (diverged)"),
             dict(cmap="viridis", vmin=0, vmax=vmax)),
            (np.abs(r) ** 2, rf"$|${ref_label}$|^2$, $t = {t:g}$", dict(cmap="viridis", vmin=0, vmax=vmax)),
            (np.maximum(np.abs(u - r) ** 2, 1e-8), rf"$|u_n - u_{{\rm ref}}|^2$, error {err:.2e}",
             dict(cmap="magma", norm=plt.matplotlib.colors.LogNorm(1e-6, 10)))]):
        ax = axes[i, j]
        ax.set_facecolor("0.55")
        im = ax.pcolormesh(gx, gy, np.where(mask, v, np.nan).T, shading="auto", rasterized=True, **style)
        ax.set_aspect("equal")
        ax.set_title(label, fontsize=10)
    if ok:
        c = centers(f[:g.N_PARAMS])
        axes[0, j].scatter(c[:, 0], c[:, 1], s=10, facecolors="none", edgecolors="r", linewidths=0.6)
        axes[0, j].set_xlim(gx[0], gx[-1]), axes[0, j].set_ylim(gy[0], gy[-1])
    fig.colorbar(im, ax=axes[2, j], shrink=0.8)
fig.suptitle(title + "; red: packet centers")
fig.savefig(os.path.join(problem.PLOTS, f"solution_{name}.png"), dpi=90, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- parameters
F = np.array([np.asarray(f)[:g.N_PARAMS] for f in frames if np.all(np.isfinite(f))]).reshape(-1, g.K_MAX, g.P_PACKET)
t = t0 + np.arange(len(F)) * g.FRAME_DT
A, B, G = F[..., 0:2], F[..., 2:4], F[..., 4:6]
Z = F[..., g.N_REAL:g.N_REAL + g.NZ] + 1j * F[..., g.N_REAL + g.NZ:]
alpha = A ** 2 + g.RHO + 1j * G
panels = [("center $b_x$", B[..., 0] + g.CX), ("center $b_y$", B[..., 1]),
          (r"Re $\alpha_x$ (decay)", alpha[..., 0].real), (r"Re $\alpha_y$ (decay)", alpha[..., 1].real),
          (r"Im $\alpha_x$ (chirp)", alpha[..., 0].imag), (r"Im $\alpha_y$ (chirp)", alpha[..., 1].imag),
          ("Re $p_x$", Z[..., 0].real), ("Im $p_x$ (wave number)", Z[..., 0].imag),
          ("Re $p_y$", Z[..., 1].real), ("Im $p_y$ (wave number)", Z[..., 1].imag),
          (r"Re $\zeta$", Z[..., 2].real), (r"Im $\zeta$", Z[..., 2].imag)]
for k, (m, nn) in enumerate(g.INDICES):
    panels += [(f"Re $c_{{{m}{nn}}}$", Z[..., 3 + k].real), (f"Im $c_{{{m}{nn}}}$", Z[..., 3 + k].imag)]
cols = 4
rows = -(-len(panels) // cols)
fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 2.6 * rows), sharex=True)
for ax, (label, v) in zip(axes.ravel(), panels):
    for j in range(g.K_MAX):
        ax.plot(t, v[:, j], color="C0" if j == 0 else plt.cm.Oranges(0.35 + 0.65 * j / g.K_MAX), lw=1.4 if j == 0 else 0.6)
    ax.axvline(1.3, color="0.6", ls=":", lw=0.8)
    ax.set_title(label, fontsize=10)
    ax.grid(alpha=0.3)
for ax in axes.ravel()[len(panels):]:
    ax.axis("off")
for ax in axes[-1]:
    ax.set_xlabel("t")
fig.suptitle(title + "\nparameters over time: packet 0 = $u_0$ (blue), the 99 others (orange); dotted: wall contact")
fig.tight_layout()
fig.savefig(os.path.join(problem.PLOTS, f"parameters_{name}.png"), dpi=90, bbox_inches="tight")
plt.close(fig)
print(os.path.join(problem.PLOTS, f"solution_{name}.png"), os.path.join(problem.PLOTS, f"parameters_{name}.png"))
