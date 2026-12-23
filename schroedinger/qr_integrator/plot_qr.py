import json
import os
import sys

import numpy as np

import compare_qr as C

# Plots of the QR integrator runs against the closed-form SVD runs (paper style of convergence_slit_grid.plot_paper):
#  results/qr_convergence_T0.4.{pdf,png}: error at t = 0.4 (outside-box mass by quadrature where rechecked) vs tau,
#      one panel per eps with QR runs; blown-up runs (error > 1e3 or non-finite) as filled markers at the top
#  results/qr_error_over_time.{pdf,png}: error vs t for eps = 2^-10, one panel per N with a QR run
#  python plot_qr.py study: the full QR study in the layout of 2d_plots/grid/convergence_grid92_T0.4_rho0.05_rc1e-09
#      (convergence_slit_grid.plot_results, runs in progress from results/partial) and its paper version
#      (plot_paper) -> results/convergence_grid92_T0.4_rho0.05_qr{.png, _table.txt, _tau_paper.pdf/.png}
#  python plot_qr.py gamma: the same for the study with the boundary term ||u_1||_Gamma^2 (QR_GAMMA=value)
#      -> results/convergence_grid92_T0.4_rho0.05_qr_gammavalue{.png, _table.txt, _tau_paper.pdf/.png}
# usage: python plot_qr.py [study | gamma | upto N]
N_GRID = (8, 16, 24, 40, 80, 160, 320, 640, 1280)  # time steps of the grid study (SVD runs at other N are left out)
T = 0.4
TOP = 5.0
STYLE = {  # label: (legend, grey level, marker, line style)
    "SVD cutoff 1e-12 (closed form)": (r"SVD, cutoff $10^{-12}$", 0.5, "o", "--"),
    "SVD cutoff 1e-9 (closed form)": (r"SVD, cutoff $10^{-9}$", 0.35, "s", ":"),
    "normal eq. (same quadrature), SVD 1e-12": (r"quadrature, SVD $10^{-12}$", 0.6, "v", "-."),
    "normal eq. (same quadrature), Cholesky": (r"quadrature, Cholesky", 0.2, "x", (0, (5, 1, 1, 1))),
    "QR (quadrature)": (r"quadrature, QR", 0.0, "D", "-"),
}


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 22,
                         "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}"})
    return plt


def eps_label(e):
    return rf"$\varepsilon = 2^{{{int(round(np.log2(e)))}}}$"


def save(fig, name):
    out = os.path.join(C.HERE, "results", name)
    fig.tight_layout()
    fig.savefig(out + ".pdf", bbox_inches="tight")
    fig.savefig(out + ".png", dpi=110, bbox_inches="tight")
    print(out + ".pdf")


def legend(target, axes, **kw):
    # one legend with the entries of all panels, in the order of STYLE
    handles = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    order = [v[0] for v in STYLE.values() if v[0] in handles]
    target.legend([handles[k] for k in order], order, **kw)


def convergence(plt, runs):
    epss = sorted({e for (lab, e, n) in runs if not lab.startswith("SVD")}, reverse=True)
    fig, axes = plt.subplots(1, len(epss), figsize=(9.5 * len(epss), 7.5), squeeze=False, sharey=True)
    for ax, e in zip(axes[0], epss):
        for label, (leg, grey, marker, ls) in STYLE.items():
            Ns = sorted(n for (lab, ee, n) in runs if lab == label and ee == e and n in N_GRID)
            if not Ns:
                continue
            tau = np.array([T / n for n in Ns])
            err = np.array([C.error_T(runs[(label, e, n)]) for n in Ns], float)
            ok = np.isfinite(err) & (err <= C.DIVERGED)
            color = str(grey)
            ax.loglog(tau[ok], err[ok], marker=marker, ls=ls, color=color, ms=9, mfc="none", mew=1.6, lw=1.6,
                      label=leg)
            ax.plot(tau[~ok], np.full(int((~ok).sum()), TOP), marker, color=color, ms=9, alpha=0.7)
        ax.axhline(TOP, color="0.8", lw=0.8, zorder=0)
        ax.text(0.98, 0.955, r"blew up", transform=ax.transAxes, ha="right", va="top", fontsize=17, color="0.4")
        ax.set_title(eps_label(e))
        ax.set_xlabel(r"time step $\tau$")
        ax.set_xlim(T / 1280 / 1.3, T / 8 * 1.3)
        ax.set_ylim(3e-2, 12)
        ax.grid(True, which="major", alpha=0.3)
    axes[0][0].set_ylabel(r"$\|u_N - u(T)\|_{L^2(\Omega)}$")
    legend(axes[0][0], axes[0], fontsize=17, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    save(fig, "qr_convergence_T0.4")
    plt.close(fig)


def over_time(plt, runs, e=2.0 ** -10):
    Ns = sorted(n for (lab, ee, n) in runs if lab == "QR (quadrature)" and ee == e)
    fig, axes = plt.subplots(1, len(Ns), figsize=(7.5 * len(Ns), 7), squeeze=False, sharey=True)
    for ax, n in zip(axes[0], Ns):
        for label, (leg, grey, marker, ls) in STYLE.items():
            r = runs.get((label, e, n))
            if r is None:
                continue
            err = np.array(r["error"], float)
            err[-1] = C.error_T(r)
            t = np.linspace(0, T, len(err))
            ok = np.isfinite(err) & (err <= C.DIVERGED)
            ax.semilogy(t[ok], err[ok], marker=marker, ls=ls, color=str(grey), ms=9, mfc="none", mew=1.6, lw=1.6,
                        label=leg)
            ax.plot(t[~ok], np.full(int((~ok).sum()), TOP), marker, color=str(grey), ms=9, alpha=0.7)
        ax.axhline(TOP, color="0.8", lw=0.8, zorder=0)
        ax.set_title(rf"{eps_label(e)}, $N = {n}$")
        ax.set_xlabel(r"time $t$")
        ax.set_ylim(1e-5, 12)
        ax.grid(True, which="major", alpha=0.3)
    axes[0][0].set_ylabel(r"$\|u_n - u(t_n)\|_{L^2(\Omega)}$")
    legend(axes[0][0], axes[0], fontsize=17, loc="lower right")
    save(fig, "qr_error_over_time")
    plt.close(fig)


EPSS_STUDY = (1.0, 0.25, 0.0625, 0.015625, 0.00390625, 0.0009765625)
QR_RESULTS = os.path.join(C.HERE, "results", "results_qr_p10_cg4_ck8_tail12_rho0.05_T0.4.jsonl")


def study():
    sys.path.insert(0, os.path.dirname(C.HERE))
    import convergence_slit_grid as S
    out = os.path.join(C.HERE, "results", "convergence_grid92_T0.4_rho0.05_qr")
    S.plot_results(QR_RESULTS, T, out, "slit, square walls, 92 Gaussians x linear polynomials on a fixed grid, GN 2, "
                   "QR of the quadrature Jacobian (no cutoff), Re alpha >= 0.05", quiet=True, epss=EPSS_STUDY)
    S.plot_paper(QR_RESULTS, out=out + "_tau_paper", epss=EPSS_STUDY)


QR_GAMMA_RESULTS = os.path.join(C.HERE, "results", "results_qr_p10_cg4_ck8_tail12_gammavalue_rho0.05_T0.4.jsonl")


def study_gamma():
    # the study of study() with the boundary term ||u_1||_Gamma^2 instead of ||(u_1 - u_0) / tau||_Gamma^2
    # (QR_GAMMA=value) -> results/convergence_grid92_T0.4_rho0.05_qr_gammavalue{.png, _table.txt, _tau_paper.pdf/.png}
    sys.path.insert(0, os.path.dirname(C.HERE))
    import convergence_slit_grid as S
    out = os.path.join(C.HERE, "results", "convergence_grid92_T0.4_rho0.05_qr_gammavalue")
    S.plot_results(QR_GAMMA_RESULTS, T, out, "slit, square walls, 92 Gaussians x linear polynomials on a fixed grid, GN 2, "
                   "QR of the quadrature Jacobian (no cutoff), Re alpha >= 0.05, boundary term ||u||_Gamma^2",
                   quiet=True, epss=EPSS_STUDY)
    # x range of the original figure (tau = T/640 ... T/8) also while only the coarse runs are done: comparable
    S.plot_paper(QR_GAMMA_RESULTS, out=out + "_tau_paper", epss=EPSS_STUDY, xlim=(5.2e-4, 6.0e-2))


def study_upto(n_max):
    # the paper plot with the runs N <= n_max only (copy of the results file filtered to N <= n_max)
    sys.path.insert(0, os.path.dirname(C.HERE))
    import convergence_slit_grid as S
    out = os.path.join(C.HERE, "results", f"convergence_grid92_T0.4_rho0.05_qr_tau_paper_N{n_max}")
    filtered = os.path.join(C.HERE, "results", f"results_qr_study_N{n_max}.jsonl")
    with open(filtered, "w") as f:
        f.writelines(v for v in open(QR_RESULTS) if json.loads(v)["N"] <= n_max)
    S.plot_paper(filtered, out=out, epss=EPSS_STUDY, xlim=(min(9e-4, T / n_max / 1.3), 7e-2), diverged=False, ylim=(3e-2, 9.0), ms=9.5)


if __name__ == "__main__":
    if "study" in sys.argv:
        study()
        sys.exit()
    if "gamma" in sys.argv:
        study_gamma()
        sys.exit()
    if "upto" in sys.argv:
        study_upto(int(sys.argv[sys.argv.index("upto") + 1]))
        sys.exit()
    plt = setup()
    runs = C.load()
    convergence(plt, runs)
    if "notime" not in sys.argv:
        over_time(plt, runs)
