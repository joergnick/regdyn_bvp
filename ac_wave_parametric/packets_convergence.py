import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from plots import save, style

# Error at t = 1.2 over the time step for the pulse that travels towards the corner (width 0.25 across), 57 packets (1254 parameters), L2(Gamma) and H1(Gamma);
# one line for each eps. Second row: without the time step part (against the midpoint rule without packets).
# usage: python packets_convergence.py plot | run 0|1 (alpha)
CONFIG, FILE = {"w": 0.07, "h": 0.14, "across": 0.25}, "results/packets_convergence.jsonl"


def runs():
    out = {}
    for file in ("results/packets_sampled.jsonl", FILE):
        for line in open(file) if os.path.exists(file) else ():
            r = json.loads(line)
            c = {"N": 120, "eps": 1e-4, **r["config"]}
            if all(c.get(k) == v for k, v in CONFIG.items()):
                out[c["alpha"], c["eps"], c["N"]] = r
    return out


def plot():
    from corner_network import DEFAULTS, reference
    style()
    done, steps = runs(), (30, 60, 120, 240, 480)
    alone = []
    for N in steps:
        domain, (exact, midpoint) = reference({**DEFAULTS, "across": CONFIG["across"]}, (3840, N))
        size = lambda u: np.sqrt(np.sum(u ** 2, axis=1) @ domain.mass)
        alone.append(100 * size(midpoint[-1] - exact[-1]) / size(exact[0]))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.6), sharex=True, sharey="row", layout="constrained")
    for alpha in (0, 1):
        for row, key in enumerate(("error", "network")):
            ax = axes[row, alpha]
            if row == 0:
                ax.plot([1.2 / N for N in steps], alone, "--", color="0.4", label="time step alone")
            for eps, color, marker in ((1e-4, "#0b559f", "o"), (1e-5, "#08306b", "s")):
                N = [n for n in steps if (alpha, eps, n) in done]
                if N:
                    ax.plot([1.2 / n for n in N], [100 * done[alpha, eps, n][key][-1] for n in N], marker=marker, color=color, ls="-" if eps == 1e-4 else ":", lw=2.2, ms=7,
                            label=r"$\varepsilon = 10^{%d}$" % round(np.log10(eps)))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([1.2 / n for n in steps], ["%g" % (1.2 / n) for n in steps])
            ax.minorticks_off()
            ax.grid(True, color="0.9")
            ax.legend(frameon=False)
            if row == 0:
                ax.set_title((r"$L^2(\Gamma)$", r"$H^1(\Gamma)$")[alpha])
            else:
                ax.set_xlabel(r"time step $\tau$")
    axes[0, 0].set_ylabel(r"total error at $t = 1.2$ [\%]")
    axes[1, 0].set_ylabel(r"without the time step part [\%]")
    for ax in axes[:, 0]:  # plain numbers, also between the powers of ten
        lo, hi = ax.get_ylim()
        t = [q for q in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if lo <= q <= hi]
        ax.set_yticks(t, ["%g" % q for q in t])
    fig.suptitle("Pulse travelling towards the corner, 57 Gaussian packets (1254 parameters)")
    save(fig, "packets_convergence")


if __name__ == "__main__":
    if sys.argv[1] == "plot":
        plot()
    else:
        import subprocess
        from packets_sampled import memory_guard, simulate
        memory_guard()
        for N, eps in ((30, 1e-4), (60, 1e-4), (240, 1e-4), (30, 1e-5), (60, 1e-5), (120, 1e-5), (240, 1e-5), (480, 1e-4), (480, 1e-5)):
            if (int(sys.argv[2]), eps, N) in runs():
                continue
            try:
                simulate({**CONFIG, "N": N, "eps": eps, "alpha": int(sys.argv[2])}, FILE)
            except Exception as e:
                print("FAILED", N, eps, repr(e), flush=True)
            subprocess.run([sys.executable, "packets_convergence.py", "plot"])
        print("finished", flush=True)
