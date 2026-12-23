import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import problem

# convergence plots of degree DEG (python plot_convergence.py DEG): the L2 error over the time step tau = T / N
# (lines per eps) and over eps (lines per N), at t = 1.2 against the exact wall-free solution and at T = 2 against
# the FD reference; diverged runs (nan) as markers at the top; -> plots/convergence_deg<DEG>.png, and a table
deg = int(sys.argv[1])  # setup (DELTA, T0, LAYOUT, INIT): the environment, as for the runs
folder = problem.run_folder(deg)
errors = json.load(open(os.path.join(folder, "errors.json")))
NS = sorted({e["N"] for e in errors.values()})
EPS = sorted({e["eps"] for e in errors.values()}, reverse=True)
runs = {(e["N"], e["eps"]): e for e in errors.values()}
rows = [("exact", "1.2", r"$t = 1.2$, against the exact solution (ghost packet)" if problem.GEOMETRY == "wall" else
         r"$t = 1.2$, against the exact solution (before the walls)")]
if any("fd" in e for e in errors.values()):
    rows.append(("fd", "2", r"$t = T = 2$, against the exact solution (ghost packet)" if problem.GEOMETRY == "wall" else
                 rf"$t = T = 2$, against the FD reference (order {problem.FD_ORDER}, $h = {problem.FD_H:g}$)"))
markers = ["s", "o", "x", "*", "D", "v"]
TOP = 3.0
fig, axes = plt.subplots(len(rows), 2, figsize=(13, 5.2 * len(rows)), squeeze=False)
for r, (ref, t, title) in enumerate(rows):
    for c, (lines, x_name) in enumerate([(EPS, "tau"), (NS, "eps")]):
        ax = axes[r, c]
        colors = plt.cm.Greys(np.linspace(0.35, 1.0, len(lines)))
        for i, line in enumerate(lines):
            keys = [(N, line) for N in NS] if x_name == "tau" else [(line, e) for e in EPS]
            keys = [k for k in keys if k in runs and ref in runs[k]]
            x = np.array([(problem.T_END - problem.T0) / N if x_name == "tau" else e for N, e in keys])
            y = np.array([runs[k][ref][t] for k in keys])
            ok = np.isfinite(y) & (y < TOP)
            ax.loglog(x[ok], y[ok], marker=markers[i % 6], color=colors[i], mfc="none", ms=7,
                      label=rf"$\varepsilon = {line:g}$" if x_name == "tau" else rf"$N = {line}$")
            ax.plot(x[~ok], [TOP] * int((~ok).sum()), markers[i % 6], color=colors[i], ms=7, alpha=0.6)
        ax.set_xlabel(r"time step $\tau = (T - t_0)/N$" if x_name == "tau" else r"regularization $\varepsilon$")
        ax.set_ylabel(r"$L^2(\Omega)$ error")
        ax.set_ylim(1e-3, TOP * 1.5)
        ax.set_title(title, fontsize=10)
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(fontsize=9, loc="lower right")
setup = (f"start at $t_0 = {problem.T0:g}$: " if problem.T0 else "") + (
    f"fit {problem.INIT} ({problem.LAYOUT} layout)" if problem.INIT else
    f"$u_0$ + 99 of amplitude 0 ({problem.LAYOUT} layout)")
gn = (f"GN {problem.GN_STEPS}, " + ("Jacobian frozen at $w_n$" if problem.RECOMPUTE >= problem.GN_STEPS else
                                      f"Jacobian every {problem.RECOMPUTE}")) + "" if False else (
    f"GN {problem.GN_STEPS}, " + ("Jacobian frozen at $w_n$" if problem.RECOMPUTE >= problem.GN_STEPS else
                                  f"Jacobian every {'' if problem.RECOMPUTE == 1 else str(problem.RECOMPUTE) + 'nd '}iteration"))
fig.suptitle(rf"semiclassical {problem.GEOMETRY} ($\delta = {problem.DELTA:g}$, $V = x^2/2$): Gaussians $\times$ polynomials of "
             rf"degree {deg}, $\theta = 1/2$, " + gn + "\n" + setup
             + "\nmarkers at the top: diverged or error > 3")
fig.tight_layout()
os.makedirs(problem.PLOTS, exist_ok=True)
out = os.path.join(problem.PLOTS, f"convergence_{os.path.basename(folder)}.png")
fig.savefig(out, dpi=100, bbox_inches="tight")
print(out)
ex_t = [t for t in ("0.4", "0.8", "1.2") if all(t in v["exact"] for v in runs.values())]
print(f"{'N':>5s} {'eps':>6s} | exact t=" + " ".join(ex_t) + " | FD t=1.2 1.6 2.0 | runtime")
for (N, e), v in sorted(runs.items()):
    ex = " ".join(f"{v['exact'][t]:7.3g}" for t in ex_t)
    fd = " ".join(f"{v['fd'][t]:7.3g}" for t in ("1.2", "1.6", "2")) if "fd" in v else "   (no FD yet)        "
    print(f"{N:5d} {e:6g} | {ex} | {fd} | {v['runtime']:6.0f} s")
