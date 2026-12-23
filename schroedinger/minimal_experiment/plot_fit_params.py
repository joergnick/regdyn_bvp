import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np

import problem
import gauss_packets as g

# the parameters of a fit of fit_initial.py (python plot_fit_params.py NAME [ITERATE]; default: the last iterate) per
# packet, start (grey) and fit (black): the centers on the slit colored by log10 of the amplitude, and per packet
# index the decays, chirps, Re/Im p, Re/Im zeta, the amplitude exp(Re zeta) max|c| and Re/Im of the coefficients
# -> plots/<NAME>_parameters.png
name = sys.argv[1]
data = pickle.load(open(os.path.join(problem.CACHE, name + ".pickle"), "rb"))
k = int(sys.argv[2]) if len(sys.argv) > 2 else len(data["iterates"]) - 1


def split(v):
    W = np.asarray(v).reshape(-1, g.P_PACKET)
    a, b, gg = W[:, 0:2], W[:, 2:4], W[:, 4:6]
    z = W[:, g.N_REAL:g.N_REAL + g.NZ] + 1j * W[:, g.N_REAL + g.NZ:]
    amp = np.exp(z[:, 2].real) * np.abs(z[:, 3:]).max(axis=1)
    centers = b + z[:, :2].real / (2 * (a ** 2 + g.RHO)) + np.array([g.CX, 0.0])
    return dict(centers=centers, decay=a ** 2 + g.RHO, chirp=gg, p=z[:, :2], zeta=z[:, 2], c=z[:, 3:], amp=amp)


s, f = split(data["iterates"][0]), split(data["iterates"][k])
idx = np.arange(len(f["amp"]))
panels = [("decay Re $\\alpha_x$", s["decay"][:, 0], f["decay"][:, 0]), ("decay Re $\\alpha_y$", s["decay"][:, 1], f["decay"][:, 1]),
          ("chirp Im $\\alpha_x$", s["chirp"][:, 0], f["chirp"][:, 0]), ("chirp Im $\\alpha_y$", s["chirp"][:, 1], f["chirp"][:, 1]),
          ("Re $p_x$", s["p"][:, 0].real, f["p"][:, 0].real), ("Im $p_x$ (wave number)", s["p"][:, 0].imag, f["p"][:, 0].imag),
          ("Re $p_y$", s["p"][:, 1].real, f["p"][:, 1].real), ("Im $p_y$ (wave number)", s["p"][:, 1].imag, f["p"][:, 1].imag),
          ("Re $\\zeta$", s["zeta"].real, f["zeta"].real), ("Im $\\zeta$", s["zeta"].imag, f["zeta"].imag)]
for j, (m, n) in enumerate(g.INDICES):
    panels += [(f"Re $c_{{{m}{n}}}$", s["c"][:, j].real, f["c"][:, j].real), (f"Im $c_{{{m}{n}}}$", s["c"][:, j].imag, f["c"][:, j].imag)]
panels.append(("amplitude $e^{Re \\zeta} \\max|c|$ (log)", s["amp"], f["amp"]))
cols = 4
rows = 1 + -(-len(panels) // cols)
fig = plt.figure(figsize=(4.2 * cols, 2.8 * rows))
ax = fig.add_subplot(rows, 2, 1)
x0, x1, y0, y1 = -3, 2.5, -3, 3
X, Y = np.meshgrid(np.linspace(x0, x1, 400), np.linspace(y0, y1, 400), indexing="ij")
ax.pcolormesh(X, Y, np.where(problem.inside(X, Y), np.abs(problem.exact_free(X, Y, problem.T0)) ** 2, np.nan),
              cmap="Greys", shading="auto")
ax.set_facecolor("0.55")
sc = ax.scatter(f["centers"][:, 0], f["centers"][:, 1], c=np.log10(np.maximum(f["amp"], 1e-12)), cmap="plasma", s=18)
fig.colorbar(sc, ax=ax, label="log10 amplitude")
ax.set_aspect("equal"); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
ax.set_title(f"centers of the fit (iterate {k}), $|u_0|^2$ in grey", fontsize=9)
for i, (label, v0, v1) in enumerate(panels):
    ax = fig.add_subplot(rows, cols, cols + 1 + i)
    ax.plot(idx, v0, "o", color="0.7", ms=2.5, label="start")
    ax.plot(idx, v1, "o", color="k", ms=2.5, label=f"iterate {k}")
    if "log" in label:
        ax.set_yscale("log")
    ax.set_title(label, fontsize=9); ax.grid(alpha=0.3); ax.tick_params(labelsize=7)
    if i == 0:
        ax.legend(fontsize=7)
fig.suptitle(f"parameters of the fit {name}, per packet (x axis: packet index); L2 error {data['errors'][k]:.2e}")
fig.tight_layout()
out = f"plots/{name}_parameters.png"
fig.savefig(out, dpi=85, bbox_inches="tight")
print(out)
print(f"amplitude: max {f['amp'].max():.3g}, median {np.median(f['amp']):.3g}, sum {f['amp'].sum():.3g}; "
      f"decay x {f['decay'][:, 0].min():.2f}-{f['decay'][:, 0].max():.2f}, y {f['decay'][:, 1].min():.2f}-{f['decay'][:, 1].max():.2f}; "
      f"|chirp| <= {np.abs(f['chirp']).max():.2f}; |Re p| <= {np.abs(f['p'].real).max():.2f}; "
      f"wave numbers x {f['p'][:, 0].imag.min():.1f}..{f['p'][:, 0].imag.max():.1f}; "
      f"center shift <= {np.abs(f['centers'] - s['centers']).max():.2f}")
order = np.argsort(f["amp"])[::-1][:6]
for j in order:
    print(f"  packet {j}: center ({f['centers'][j, 0]:.2f}, {f['centers'][j, 1]:.2f}), amplitude {f['amp'][j]:.3g}, "
          f"decay ({f['decay'][j, 0]:.2f}, {f['decay'][j, 1]:.2f}), wave vector ({f['p'][j, 0].imag:.1f}, {f['p'][j, 1].imag:.1f}), "
          f"c = {np.round(f['c'][j] * np.exp(f['zeta'][j]), 1)}")
