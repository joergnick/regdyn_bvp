# The QR convergence plots (paper style, both boundary variants) with the fast validation runs drawn on top
# (red crosses at the same (tau, error)): results/validation_overlay.{pdf,png}
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
QRR = os.path.join(HERE, "..", "qr_integrator", "results")
T, TOP, DIVERGED = 0.4, 5.0, 1e3
EPSS = (1.0, 0.25, 0.0625, 0.015625, 0.00390625, 0.0009765625)
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 20})
pairs = [(r"$\|(u_1 - u_0)/\tau\|_\Gamma^2$ (original)", "results_qr_p10_cg4_ck8_tail12_rho0.05_T0.4.jsonl",
          "results_qr_p10_cg4_ck8_tail12_fast_rho0.05_T0.4.jsonl"),
         (r"$\|u_1\|_\Gamma^2$", "results_qr_p10_cg4_ck8_tail12_gammavalue_rho0.05_T0.4.jsonl",
          "results_qr_p10_cg4_ck8_tail12_gammavalue_fast_rho0.05_T0.4.jsonl")]


def load(p):
    out = {}
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line)
            out[(round(r["eps"], 12), r["N"])] = r["error"][-1]
    return out


def shown(e):
    return TOP if not math.isfinite(e) or e > DIVERGED else e


fig, axes = plt.subplots(1, 2, figsize=(19, 7.5), sharey=True)
markers = ["s", "o", "x", "*", "D", "v"]
colors = plt.cm.Greys(np.linspace(0.35, 1.0, len(EPSS)))
for ax, (title, qr, fast) in zip(axes, pairs):
    Qr, Fa = load(os.path.join(QRR, qr)), load(os.path.join(HERE, "results", fast))
    for i, eps in enumerate(EPSS):
        Ns = sorted(n for e, n in Qr if abs(e - eps) < 1e-12)
        tau = np.array([T / n for n in Ns]); err = np.array([Qr[(round(eps, 12), n)] for n in Ns])
        ok = np.isfinite(err) & (err <= DIVERGED)
        ax.loglog(tau[ok], err[ok], marker=markers[i], color=colors[i], ms=9, mfc="none",
                  label=rf"$\varepsilon = 2^{{{round(math.log2(eps))}}}$")
        ax.plot(tau[~ok], np.full((~ok).sum(), TOP), markers[i], color=colors[i], ms=9, alpha=0.6)
    first = True
    for (eps, n), e in sorted(Fa.items()):
        ax.plot(T / n, shown(e), "+", color="tab:red", ms=16, mew=2.2, label="fast" if first else None)
        first = False
    ax.axhline(TOP, color="0.8", lw=0.8, zorder=0)
    ax.set_title(title)
    ax.set_xlabel(r"time step $\tau$")
    ax.set_xlim(5.2e-4, 6.0e-2); ax.set_ylim(3e-2, 12)
    ax.grid(True, which="major", alpha=0.3)
axes[0].set_ylabel(r"$\|u_N - u(T)\|_{L^2(\Omega)}$")
axes[0].legend(fontsize=15, loc="upper left", ncol=2)
fig.tight_layout()
out = os.path.join(HERE, "results", "validation_overlay")
fig.savefig(out + ".pdf", bbox_inches="tight"); fig.savefig(out + ".png", dpi=100, bbox_inches="tight")
print(out + ".pdf")
