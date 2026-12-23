import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np

import problem

# the packet parameters of runs with different polynomial degrees side by side (python compare_params.py EPS N DEG ...;
# start time: env MINI_T0): per parameter one panel per degree, same time axis and same y-range in a row; packet 0 blue,
# the others orange -> plots/parameters_compare_N<N>_eps<EPS>[_t0<T0>]_deg<DEGS>.png
eps, N, degs = float(sys.argv[1]), int(sys.argv[2]), [int(d) for d in sys.argv[3:]]
t0 = problem.T0
N_REAL, K = 6, 100
runs = {}
for d in degs:
    folder = problem.run_folder(d)
    frames = pickle.load(open(os.path.join(folder, f"N{N}_eps{eps:g}.pickle"), "rb"))["frames"]
    nb = (d + 1) * (d + 2) // 2
    indices = [(m, n) for m in range(d + 1) for n in range(d + 1) if m + n <= d]
    P = N_REAL + 2 * (3 + nb)
    F = np.array([np.asarray(f)[:K * P] for f in frames if np.all(np.isfinite(f))]).reshape(-1, K, P)
    A, B, G = F[..., 0:2], F[..., 2:4], F[..., 4:6]
    Z = F[..., N_REAL:N_REAL + 3 + nb] + 1j * F[..., N_REAL + 3 + nb:]
    alpha = A ** 2 + 0.1 + 1j * G  # RHO = 0.1
    p = {"center $b_x$": B[..., 0] - 1.5, "center $b_y$": B[..., 1],  # CX = -1.5
         r"Re $\alpha_x$ (decay)": alpha[..., 0].real, r"Re $\alpha_y$ (decay)": alpha[..., 1].real,
         r"Im $\alpha_x$ (chirp)": alpha[..., 0].imag, r"Im $\alpha_y$ (chirp)": alpha[..., 1].imag,
         "Re $p_x$": Z[..., 0].real, "Im $p_x$ (wave number)": Z[..., 0].imag,
         "Re $p_y$": Z[..., 1].real, "Im $p_y$ (wave number)": Z[..., 1].imag,
         r"Re $\zeta$": Z[..., 2].real, r"Im $\zeta$": Z[..., 2].imag}
    for k, (m, n) in enumerate(indices):
        p[f"Re $c_{{{m}{n}}}$"], p[f"Im $c_{{{m}{n}}}$"] = Z[..., 3 + k].real, Z[..., 3 + k].imag
    runs[d] = (t0 + np.arange(len(F)) * 0.01, p, len(frames) - 1 > len(F) - 1)
names = list(dict.fromkeys(name for d in degs for name in runs[d][1]))
cols = 2  # parameter pairs per row
nd = len(degs)
rows = -(-len(names) // cols)
fig, axes = plt.subplots(rows, cols * nd, figsize=(3.3 * cols * nd, 2.3 * rows), sharex=True)
t_end = max(t[-1] for t, _, _ in runs.values())
for i, name in enumerate(names):
    r, c = divmod(i, cols)
    vals = [runs[d][1][name] for d in degs if name in runs[d][1]]
    lo, hi = min(np.min(v) for v in vals), max(np.max(v) for v in vals)
    pad = 0.05 * (hi - lo + 1e-12)
    for j, d in enumerate(degs):
        ax = axes[r, c * nd + j]
        t, p, diverged = runs[d]
        if name in p:
            for k in range(K):
                ax.plot(t, p[name][:, k], color="C0" if k == 0 else plt.cm.Oranges(0.35 + 0.65 * k / K),
                        lw=1.4 if k == 0 else 0.6)
            if diverged:
                ax.axvline(t[-1], color="r", ls=":", lw=0.8)
        else:
            ax.text(0.5, 0.5, "-", transform=ax.transAxes, ha="center")
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(t0, problem.T_END)
        ax.set_title(f"{name}, degree {d}", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
for ax in axes.ravel()[len(names) * nd:] if False else []:
    ax.axis("off")
for r in range(rows):
    for c in range(cols):
        if r * cols + c >= len(names):
            for j in range(nd):
                axes[r, c * nd + j].axis("off")
fig.suptitle(rf"parameters over time, $N = {N}$, $\varepsilon = {eps:g}$" + (rf", start at $t_0 = {t0:g}$" if t0 else "")
             + f": degrees {', '.join(map(str, degs))} side by side (same y-range per parameter); packet 0 blue, the "
             "others orange; red dotted: divergence")
fig.tight_layout()
os.makedirs("plots", exist_ok=True)
out = (f"plots/parameters_compare_N{N}_eps{eps:g}" + (f"_t0{t0:g}" if t0 else "")
       + ("" if problem.LAYOUT == "grid" else f"_{problem.LAYOUT}") + f"_deg{''.join(map(str, degs))}.png")
fig.savefig(out, dpi=80, bbox_inches="tight")
print(out)
