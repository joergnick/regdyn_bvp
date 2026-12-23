import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from schroedinger_1d import FOLDER_1D

# Convergence study for schroedinger_1d_study: grid of eps and N per ansatz, run in parallel worker processes,
# results appended to RESULTS (one json line per run) and the plots redrawn after every finished run.
#   python convergence_1d.py run [ansatz ...]     python convergence_1d.py gn     python convergence_1d.py plot

RESULTS = os.path.join(FOLDER_1D, "results_1d.jsonl")
ANSATZES = ["nn_w10_d3", "gauss_poly_K10", "gauss_fourier_K10"]
LABELS = {"nn_w10_d3": "network 3 x 10, tanh (262 parameters), Gauss-Legendre 16 x 8",
          "gauss_poly_K10": "10 Gaussians x (d + f x) (100 parameters), Gauss-Legendre 16 x 8",
          "gauss_fourier_K10": "10 Gaussians x Fourier k = 0..3 (140 parameters), Gauss-Legendre 16 x 8",
          "gauss_poly_K10_deg10": "10 Gaussians x polynomial of degree 10 (280 parameters), Gauss-Legendre 16 x 8",
          "gauss_poly_K10_deg20": "10 Gaussians x polynomial of degree 20 (480 parameters), Gauss-Legendre 16 x 8"}
EPS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
NS = [20, 40, 80, 160, 320, 640, 1280]
MARKERS = ["s", "o", "x", "*", "D", "+", "v", "^", "P"]
# larger grid for the network with GN 10, no damping, Jacobian recomputed in every iteration
LARGE_TAG = "GN10_d1.0_rec"
EPS_LARGE = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]
NS_LARGE = [20, 40, 80, 160, 320, 640, 1280, 2560, 5120]
# Gauss-Newton variants (tag: keyword arguments of run); "" is the baseline (GN 5, damping 0.9, frozen Jacobian)
VARIANTS = {"": dict(),
            "GN1_d1.0": dict(gauss_steps=1, damping=1.0),
            "GN2_d0.9": dict(gauss_steps=2),
            "GN10_d0.9": dict(gauss_steps=10),
            "GN20_d0.9": dict(gauss_steps=20),
            "GN5_d1.0": dict(damping=1.0),
            "GN10_d1.0": dict(gauss_steps=10, damping=1.0),
            "GN5_d0.9_rec": dict(recompute_jacobian=True),
            "GN5_d1.0_rec": dict(damping=1.0, recompute_jacobian=True),
            "GN10_d1.0_rec": dict(gauss_steps=10, damping=1.0, recompute_jacobian=True),
            "GN10_d1.0_rec2": dict(gauss_steps=10, damping=1.0, recompute_every=2)}
VARIANT_LABELS = {"": "GN 5, damping 0.9, frozen Jacobian (baseline)"}
for _tag, _kw in VARIANTS.items():
    if _tag:
        VARIANT_LABELS[_tag] = (f"GN {_kw.get('gauss_steps', 5)}, damping {_kw.get('damping', 0.9)}, "
                                + ("Jacobian every 2nd iteration" if _kw.get("recompute_every") == 2 else
                                   f"{'recomputed' if _kw.get('recompute_jacobian') else 'frozen'} Jacobian"))
GN_FOLDER = os.path.join(FOLDER_1D, "gn_variants")


def load(tag=""):
    # runs of one variant (tag "": the baseline)
    if not os.path.exists(RESULTS):
        return []
    return [r for r in (json.loads(line) for line in open(RESULTS)) if r.get("tag", "") == tag]


def convergence_plots(tag="", eps_list=EPS, ns=NS, ansatzes=ANSATZES, large=False):
    # large: the grid EPS_LARGE x NS_LARGE, bigger figures, saved as convergence_1d_<ansatz>_<x>_<tag>_large.png
    runs = load(tag)
    for ansatz in ansatzes:
        mine = {(r["eps"], r["N"]): r for r in runs if r["ansatz"] == ansatz}
        if not mine:
            continue
        for x_name, x_values, line_name, line_values in [("tau", ns, "eps", eps_list), ("eps", eps_list, "N", ns)]:
            colors = plt.cm.Greys(np.linspace(0.35, 1.0, len(line_values)))
            fig, axes = plt.subplots(1, 2, figsize=(18, 7.5) if large else (13, 5.2))
            for i, line_value in enumerate(line_values):
                pts = [mine.get((line_value, x) if x_name == "tau" else (x, line_value)) for x in x_values]
                xs = [0.5 / x if x_name == "tau" else x for x in x_values]
                for ax, key in zip(axes, ["error", "defect_sum"]):
                    ys = [np.nan if p is None or not p["ok"] else (p["error"][-1] if key == "error" else p[key])
                          for p in pts]
                    label = f"eps = {line_value:g}" if line_name == "eps" else f"N = {line_value}"
                    ax.loglog(xs, ys, marker=MARKERS[i], color=colors[i], label=label, ms=7, mfc="none")
                    diverged = [x for x, p in zip(xs, pts) if p is not None and not p["ok"]]
                    ax.plot(diverged, [3.0] * len(diverged), MARKERS[i], color=colors[i], ms=7, alpha=0.6)
            ref = np.array(xs)
            if x_name == "tau":
                axes[0].loglog(ref, 0.3 * (ref / ref[0]) ** 2, "k--", lw=1, label="O(tau^2)")
            else:
                axes[0].loglog(ref, 0.3 * ref / ref[0], "k--", lw=1, label="O(eps)")
                axes[1].loglog(ref, 0.3 * ref / ref[0], "k--", lw=1, label="O(eps)")
            for ax, title in zip(axes, ["L2(Omega) error at T = 0.5 (exact solution)",
                                        "projection error bound h sum_n delta_n"]):
                ax.set_xlabel("time step tau" if x_name == "tau" else "regularization eps")
                ax.set_title(title)
                ax.set_ylim(1e-6 if large else 1e-5, 5)
                ax.grid(True, which="major", alpha=0.3)
                ax.legend(fontsize=8, loc="lower right")
            axes[0].text(0.02, 0.97, "markers at 3: diverged", transform=axes[0].transAxes, va="top", fontsize=8)
            fig.suptitle(f"1D Schroedinger, Dirichlet on (-2, 2): {LABELS[ansatz]}\n"
                         f"theta = 1/2, {VARIANT_LABELS[tag]}")
            fig.tight_layout()
            out = (os.path.join(FOLDER_1D, f"convergence_1d_{ansatz}_{x_name}_{tag}_large.png") if large else
                   os.path.join(FOLDER_1D, f"convergence_1d_{ansatz}_{x_name}.png") if not tag else
                   os.path.join(GN_FOLDER, f"convergence_1d_{ansatz}_{x_name}_{tag}.png"))
            fig.savefig(out, dpi=110)
            plt.close(fig)


def solution_plots():
    # space-time plots of the run with the smallest final error per ansatz, recomputed with dense frames:
    # |u| and Re u of the numerical solution, the pointwise error and the L2 error
    import jax.numpy as jnp
    from schroedinger_1d_study import make_ansatz, exact, run
    x = jnp.linspace(-2, 2, 401)
    for ansatz_name in ANSATZES:
        runs = [r for r in load() if r["ansatz"] == ansatz_name and r["ok"]]
        if not runs:
            continue
        best = min(runs, key=lambda r: r["error"][-1])
        dense = run(ansatz_name, best["eps"], best["N"], n_frames=min(best["N"], 160))
        ansatz = make_ansatz(ansatz_name)
        ts = np.array(dense["t"])
        u = np.stack([np.asarray(ansatz.u(jnp.array(p), x)) for p in dense["frames"]])
        ue = np.stack([np.asarray(exact(x, t)) for t in ts])
        abs_max, re_max = np.abs(ue).max(), np.abs(ue.real).max()

        plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 12})
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        for col, (part, name, style) in enumerate([
                (np.abs, "$|u_n|$", dict(cmap="Blues", vmin=0, vmax=abs_max)),
                (np.real, r"$\mathrm{Re}\, u_n$", dict(cmap="RdBu_r", vmin=-re_max, vmax=re_max))]):
            ax = axes[0, col]
            im = ax.pcolormesh(np.asarray(x), ts, part(u), shading="auto", rasterized=True, **style)
            fig.colorbar(im, ax=ax)
            ax.set_title(f"{name}, numerical")
            ax.set_xlabel("$x$")
            ax.set_ylabel("$t$")
        ax = axes[1, 0]
        error = np.abs(u - ue)
        im = ax.pcolormesh(np.asarray(x), ts, np.maximum(error, 1e-7), shading="auto", rasterized=True,
                           cmap="Oranges", norm=matplotlib.colors.LogNorm(vmin=1e-5, vmax=max(error.max(), 1e-4)))
        fig.colorbar(im, ax=ax)
        ax.set_title(r"$|u_n - u(t_n)|$")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$t$")
        ax = axes[1, 1]
        ax.semilogy(ts, dense["error"], color="C0", label=r"$L^2(\Omega)$ error")
        ax.semilogy(ts, np.abs(np.array(dense["norm"]) - 1), color="C1", ls="--", label=r"$|\,\|u_n\| - 1|$")
        ax.set_xlabel("$t$")
        ax.set_title(rf"$\varepsilon = {best['eps']:g}$, $N = {best['N']}$ (best run), runtime {dense['runtime']:.1f} s")
        ax.legend()
        fig.suptitle(rf"1D Schr\"odinger, Dirichlet on $(-2, 2)$: {LABELS[ansatz_name]}")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(FOLDER_1D, f"spacetime_1d_{ansatz_name}.{ext}"), dpi=100)
        plt.close(fig)


def gn_plots():
    # per ansatz and eps: error at T over tau, one line per Gauss-Newton variant
    runs = [r for tag in VARIANTS for r in load(tag)]
    eps_shown = [1e-2, 1e-3, 1e-4]
    colors = plt.cm.tab10(np.arange(len(VARIANTS)))
    for ansatz in ANSATZES:
        fig, axes = plt.subplots(1, len(eps_shown), figsize=(6 * len(eps_shown), 5.5), sharey=True)
        for ax, eps in zip(axes, eps_shown):
            for i, tag in enumerate(VARIANTS):
                mine = {r["N"]: r for r in runs if r["ansatz"] == ansatz and r["eps"] == eps and r["tag"] == tag}
                Ns = [N for N in NS if N in mine]
                xs = [0.5 / N for N in Ns]
                ys = [mine[N]["error"][-1] if mine[N]["ok"] else np.nan for N in Ns]
                style = dict(color="k", lw=2.5) if tag == "" else dict(color=colors[i], lw=1.2)
                ax.loglog(xs, ys, marker=MARKERS[i % len(MARKERS)], ms=6, mfc="none", label=VARIANT_LABELS[tag],
                          **style)
                diverged = [x for x, N in zip(xs, Ns) if not mine[N]["ok"]]
                ax.plot(diverged, [3.0 * 0.8 ** i] * len(diverged), MARKERS[i % len(MARKERS)], ms=6,
                        **{k: v for k, v in style.items() if k == "color"})
            ax.set_title(f"eps = {eps:g}")
            ax.set_xlabel("time step tau")
            ax.set_ylim(1e-4, 5)
            ax.grid(True, alpha=0.3)
        axes[0].set_ylabel("L2(Omega) error at T = 0.5 (markers near 3: diverged)")
        axes[-1].legend(fontsize=7, loc="lower right")
        fig.suptitle(f"Gauss-Newton variants, {LABELS[ansatz]}")
        fig.tight_layout()
        fig.savefig(os.path.join(FOLDER_1D, f"gn_variants_1d_{ansatz}.png"), dpi=110)
        plt.close(fig)


def worker(group):
    # all runs of one (ansatz, variant) group in this process: the integrator is compiled once
    from schroedinger_1d_study import run
    results = []
    for ansatz, eps, N, kwargs in group:
        kwargs = dict(kwargs)
        tag = kwargs.pop("tag", "")
        metrics = run(ansatz, eps, N, **kwargs)
        metrics["tag"] = tag
        results.append(metrics)
    return results


def run_grid(ansatzes, configs=None, processes=8):
    import multiprocessing as mp
    done = {(r["ansatz"], r["eps"], r["N"]) for r in load()}
    if configs is None:
        configs = [(a, eps, N, {}) for N in NS for eps in EPS for a in ansatzes if (a, eps, N) not in done]
    if not configs:
        return
    from schroedinger_1d_study import make_ansatz, fit_initial_condition
    for a in {c[0] for c in configs}:
        fit_initial_condition(make_ansatz(a), verbose=False)
    groups = {}
    for c in configs:
        groups.setdefault((c[0], c[3].get("tag", ""), c[1]), []).append(c)
    # largest groups (Fourier, recomputed Jacobian) first
    order = sorted(groups.values(), key=lambda g: -sum(c[2] for c in g) * (3 if "rec" in g[0][3].get("tag", "")
                                                                          else 1))
    with mp.get_context("spawn").Pool(processes) as pool:
        for results in pool.imap_unordered(worker, order):
            with open(RESULTS, "a") as f:
                for metrics in results:
                    f.write(json.dumps(metrics) + "\n")
            m = results[0]
            print(f"{m['ansatz']} {m['tag'] or 'baseline'}: {len(results)} runs, integration "
                  f"{sum(r['runtime'] for r in results):.1f} s", flush=True)
            if configs[0][3]:
                for tag in VARIANTS:
                    convergence_plots(tag)
                gn_plots()
            else:
                convergence_plots()
    if not configs[0][3]:
        solution_plots()


def run_gn_variants(ansatzes, Ns=(80, 160, 320, 640, 1280)):
    os.makedirs(GN_FOLDER, exist_ok=True)
    done = {(r["ansatz"], r["eps"], r["N"], r["tag"]) for tag in VARIANTS for r in load(tag)}
    configs = [(a, eps, N, dict(VARIANTS[tag], tag=tag)) for N in Ns for tag in VARIANTS if tag
               for eps in EPS for a in ansatzes if (a, eps, N, tag) not in done]
    run_grid(ansatzes, configs)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run_grid(sys.argv[2:] or ANSATZES)
    elif sys.argv[1] == "large":
        ansatz = sys.argv[2] if len(sys.argv) > 2 else "nn_w10_d3"
        done = {(r["eps"], r["N"]) for r in load(LARGE_TAG) if r["ansatz"] == ansatz}
        configs = [(ansatz, eps, N, dict(VARIANTS[LARGE_TAG], tag=LARGE_TAG))
                   for N in NS_LARGE for eps in EPS_LARGE if (eps, N) not in done]
        if configs:
            run_grid([ansatz], configs)
        convergence_plots(LARGE_TAG, EPS_LARGE, NS_LARGE, [ansatz], large=True)
    elif sys.argv[1] == "gn":
        run_gn_variants(sys.argv[2:] or ANSATZES)
    else:
        convergence_plots()
        for tag in VARIANTS:
            if tag:
                convergence_plots(tag)
        gn_plots()
        solution_plots()
