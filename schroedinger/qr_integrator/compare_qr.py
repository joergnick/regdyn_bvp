import glob
import json
import os
import sys

import numpy as np

# Comparison of the QR integrator runs (results/results_*.jsonl) with the closed-form SVD runs of the grid study
# (cutoff 1e-12 and 1e-9): table of the error at t = 0.1 ... 0.4, discarded updates, runtime; plot of the error at
# t = 0.4 against tau per eps (one panel per eps that has QR runs) -> results/compare_qr_svd.png
# usage: python compare_qr.py
HERE = os.path.dirname(os.path.abspath(__file__))
GRID = os.path.join(os.path.dirname(HERE), "2d_plots", "grid")
SOURCES = {"SVD cutoff 1e-12 (closed form)": os.path.join(GRID, "results_slit_gauss_grid_T0.4_rho0.05.jsonl"),
           "SVD cutoff 1e-9 (closed form)": os.path.join(GRID, "results_slit_gauss_grid_T0.4_rho0.05_rc1e-09.jsonl")}
for f in sorted(glob.glob(os.path.join(HERE, "results", "results_*.jsonl"))):
    name = os.path.basename(f)[len("results_"):].split("_rho")[0]
    SOURCES[{"qr_p10_cg4_ck8_tail12": "QR (quadrature)", "normal_p10_cg4_ck8_tail12": "normal eq. (same quadrature), SVD 1e-12",
             "cholesky_p10_cg4_ck8_tail12": "normal eq. (same quadrature), Cholesky"}.get(name, name)] = f
DIVERGED = 1e3
# error at t = 0.4 with the outside-box mass by tree quadrature (recheck_errors.py); replaces the closed-form value,
# which cancels for narrow packets (negative outside mass -> NaN)
RECHECK = os.path.join(HERE, "results", "recheck_errors.jsonl")
RECHECK_LABEL = {"1e-12": "SVD cutoff 1e-12 (closed form)", "1e-9": "SVD cutoff 1e-9 (closed form)",
                 "qr_p10_cg4_ck8_tail12": "QR (quadrature)",
                 "normal_p10_cg4_ck8_tail12": "normal eq. (same quadrature), SVD 1e-12"}


def load():
    runs = {}
    for label, f in SOURCES.items():
        if not os.path.exists(f):
            continue
        for line in open(f):
            r = json.loads(line)
            runs[(label, round(r["eps"], 12), r["N"])] = r  # the last run counts
    if os.path.exists(RECHECK):
        for line in open(RECHECK):
            c = json.loads(line)
            key = (RECHECK_LABEL.get(c["method"], c["method"]), round(c["eps"], 12), c["N"])
            if key in runs:
                runs[key]["error_T"] = c["error"]
    return runs


def error_T(r):
    # error at t = 0.4: rechecked value if available, else the closed-form one
    return r.get("error_T", r["error"][-1])


def table(runs):
    qr_keys = sorted({(e, n) for (lab, e, n) in runs if not lab.startswith("SVD")}, key=lambda k: (-k[0], k[1]))
    print(f"{'eps':>10} {'N':>5} {'method':42s} " + " ".join(f"{'t=' + str(t):>9s}" for t in (0.1, 0.2, 0.3, 0.4))
          + f" {'t=0.4 quad':>12s} {'discarded':>9s} {'runtime':>8s}")
    print("(t=0.1..0.4: closed-form evaluation as stored; 't=0.4 quad': outside mass by quadrature, * = not rechecked)")
    for e, n in qr_keys:
        for label in SOURCES:
            r = runs.get((label, e, n))
            if r is None:
                continue
            err = r["error"]
            print(f"{e:10.6g} {n:5d} {label:42s} " + " ".join(f"{err[i]:9.3e}" for i in (2, 4, 6, 8))
                  + f" {error_T(r):11.3e}{'' if 'error_T' in r else '*'}"
                  + f" {sum(r['discarded_updates']):9d} {r['runtime']:7.0f}s")
        print()


def plot(runs, out=os.path.join(HERE, "results", "compare_qr_svd.png")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epss = sorted({e for (lab, e, n) in runs if not lab.startswith("SVD")}, reverse=True)
    if not epss:
        return
    styles = {"SVD cutoff 1e-12 (closed form)": ("#9a9a9a", "o", "--"), "SVD cutoff 1e-9 (closed form)": ("#2a78d6", "s", "--"),
              "QR (quadrature)": ("#d6452a", "D", "-"), "normal eq. (same quadrature), SVD 1e-12": ("#1baf7a", "v", "-")}
    fig, axes = plt.subplots(1, len(epss), figsize=(5.2 * len(epss), 4.4), squeeze=False)
    for ax, e in zip(axes[0], epss):
        Ns_qr = [n for (lab, ee, n) in runs if ee == e and not lab.startswith("SVD")]
        lo, hi = min(Ns_qr) / 2, max(Ns_qr) * 2
        for label in SOURCES:
            pts = sorted((n, error_T(runs[(label, e, n)])) for (lab, ee, n) in runs
                         if lab == label and ee == e and lo <= n <= hi)
            if not pts:
                continue
            color, marker, ls = styles.get(label, ("k", "x", "-"))
            tau = np.array([0.4 / n for n, _ in pts])
            err = np.array([v for _, v in pts], float)
            ok = np.isfinite(err) & (err <= DIVERGED)
            ax.loglog(tau[ok], err[ok], color=color, marker=marker, ls=ls, ms=6, lw=1.5, label=label)
            ax.plot(tau[~ok], np.full(int((~ok).sum()), 3.0), ls="none", marker="^", ms=9, color=color)
        ax.set_title(rf"$\varepsilon = 2^{{{int(round(np.log2(e)))}}}$: error at t = 0.4 (triangles at 3: blew up)",
                     fontsize=10)
        ax.set_xlabel(r"$\tau$")
        ax.set_ylabel("L2 error at t = 0.4")
        ax.set_ylim(3e-2, 5)
        ax.grid(True, which="major", color="0.9")
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    runs = load()
    table(runs)
    if "noplot" not in sys.argv:
        plot(runs)
