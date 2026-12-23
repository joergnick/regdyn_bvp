import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Half-plane results: relative L2(Omega) error at T against N (one panel per case, one color per eps, line style per
# trace norm), the boundary errors ||u||_Gamma, ||d_y u||_Gamma at T, and a table.
# usage: python plot_halfplane.py [CASE ...]
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def load(case):
    f = os.path.join(RES, f"halfplane_{case}.jsonl")
    if not os.path.exists(f):
        return []
    rs = {}
    for r in map(json.loads, open(f)):
        rs[(r["eps"], r["N"], r["alpha"], r["beta"])] = r  # the last run of a setting
    return list(rs.values())


def norm_label(alpha, beta):
    return ("L2" if beta == 1 else f"{beta:g} L2") + ("" if alpha == 0 else f" + {alpha:g} H1")


def main(cases):
    styles = ["-", "--", ":", "-."]
    for case in cases:
        rs = load(case)
        if not rs:
            continue
        epss = sorted({r["eps"] for r in rs}, reverse=True)
        norms = sorted({(r["alpha"], r["beta"]) for r in rs})
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(epss)))
        lines = []
        for ie, eps in enumerate(epss):
            for k, nb in enumerate(norms):
                sel = sorted((r for r in rs if r["eps"] == eps and (r["alpha"], r["beta"]) == nb), key=lambda r: r["N"])
                if not sel:
                    continue
                lines.append((eps, nb, sel))
                # plotted: runs that neither blew up (rel. error > 10) nor collapsed to u ~ 0 (||u||_Gamma < 1e-10)
                sel = [r for r in sel if np.isfinite(r["rel_error"][-1]) and r["rel_error"][-1] < 10
                       and r["gamma_l2"][-1] > 1e-10]
                if not sel:
                    continue
                N = [r["N"] for r in sel]
                for ax, key in zip(axs, ("rel_error", "gamma_l2", "gamma_h1")):
                    ax.loglog(N, [r[key][-1] for r in sel], styles[k % 4], marker="o", ms=4, color=colors[ie],
                              label=f"eps {eps:g}, {norm_label(*nb)}" if key == "rel_error" else None)
        for ax, t in zip(axs, ("relative L2(Omega) error at T (blow-ups omitted)", "||u||_L2(Gamma) at T", "||d_y u||_L2(Gamma) at T")):
            ax.set_title(t)
            ax.set_xlabel("N")
            ax.grid(True, which="both", alpha=0.3)
        axs[0].legend(fontsize=7)
        fig.suptitle(f"half-plane, case {case}")
        fig.tight_layout()
        fig.savefig(os.path.join(RES, f"halfplane_{case}.png"), dpi=120)
        plt.close(fig)
        with open(os.path.join(RES, f"halfplane_{case}_table.txt"), "w") as out:
            head = f"case {case}: relative L2 error at T | ||u||_Gamma at T | ||d_y u||_Gamma at T | max GN ratio"
            print(head)
            out.write(head + "\n")
            for eps, nb, sel in lines:
                for r in sel:
                    s = (f"  eps {eps:<10.4g} {norm_label(*nb):<14s} N {r['N']:<5d} {r['rel_error'][-1]:10.3e} "
                         f"{r['gamma_l2'][-1]:10.3e} {r['gamma_h1'][-1]:10.3e} {np.nanmax(r['gn_ratios']):8.2f}"
                         f"  ({r['runtime']:.0f} s)")
                    print(s)
                    out.write(s + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["S0", "S2", "S4", "SN", "HN", "H4"])
