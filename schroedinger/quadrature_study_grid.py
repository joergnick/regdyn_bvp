import json
import os
import pickle
import sys
import time

# Quadrature / discretization variants of one run of schroedinger_2d_slit_gauss_grid (same env as
# convergence_slit_grid: GRID_CHECKER=1, GRID_GN=2, GRID_SOLVER=svd, GRID_T=0.4, GRID_RHO=...), selected by
#   ADAPT_GAMMA_NODES (10), ADAPT_GAMMA_PANEL (0.25), ADAPT_GAMMA_YMAX (6 = box; inf: faces |y| >= A in closed form),
#   ADAPT_SUB (0.25), ADAPT_TERMS (60), ADAPT_SVD_RCOND (1e-12); restart only: QSTUDY_PERTURB (relative noise
#   on the start parameters), QSTUDY_SEED
# usage: python quadrature_study_grid.py restart eps N k0 : from frame k0 (t = 0.05 k0) of the stored default run
#        (eps, N) to T with the variant; | full eps N : the whole run with the variant
# results: 2d_plots/grid/quadrature_study.jsonl (variant, error per frame, GN ratios, runtime)
os.environ.setdefault("GRID_FAMILY", "quadrature_study_full")  # full runs: results_quadrature_study_full.jsonl
import numpy as np  # noqa: E402

import schroedinger_2d_slit_gauss_grid as G  # noqa: E402

M, slit, jnp = G.M, G.slit, G.jnp
OUT = os.path.join(G.FOLDER, "quadrature_study.jsonl")
VARIANT = {k: os.environ.get(k) for k in ("ADAPT_GAMMA_NODES", "ADAPT_GAMMA_PANEL", "ADAPT_GAMMA_YMAX", "ADAPT_SUB",
                                          "ADAPT_TERMS", "ADAPT_SVD_RCOND", "QSTUDY_PERTURB", "QSTUDY_SEED") if os.environ.get(k) is not None}
NAME = ", ".join(f"{k.split("_", 1)[1].lower()} {v}" for k, v in VARIANT.items()) or "default"


def base_frames(eps, N):
    # the frames of the stored run with the default quadrature
    f = G.frames_file(eps, N)
    if M.QUAD_TAG:
        f = f.replace(M.QUAD_TAG, "", 1)
    with open(f, "rb") as fh:
        return pickle.load(fh)


def errors(frames):
    # full error (box + mass outside the box) of every frame (nan frames: nan)
    out = []
    for i, fr in enumerate(frames):
        if not np.all(np.isfinite(fr)):
            out.append(float("nan"))
            continue
        padded = [np.full_like(frames[0], np.nan)] * i + [fr]
        out += G.full_errors([slit.errors(padded, M.evaluate, slit.T_END, 10)[i][0]], G.outside_masses([fr]))
    return out


def restart(eps, N, k0, T=G.T_RUN):
    n_frames = int(round(T / 0.05))
    frames0 = base_frames(eps, N)
    w, active = np.array(frames0[k0][:M.N_PARAMS]), np.array(frames0[k0][M.N_PARAMS:])
    # QSTUDY_PERTURB: relative random perturbation of all parameters of the start (rounding-level sensitivity)
    pert = float(os.environ.get("QSTUDY_PERTURB", 0))
    if pert:
        rng = np.random.default_rng(int(os.environ.get("QSTUDY_SEED", 0)))
        w = w * (1 + pert * rng.standard_normal(w.shape))
    act = jnp.array(active)
    step, _ = M.make_step(with_rejected=True)
    tau, per_frame = T / N, N // n_frames
    box, frozen, ratios, rejected = G.error_box(), [], [], []
    frames = list(frames0[:k0 + 1])
    start = time.time()
    for n in range(k0 * per_frame, N):
        w_new, ratio, rej = step(jnp.array(w), act, tau, eps, jnp.array(w))
        w = np.array(w_new)
        if np.all(np.isfinite(w)):
            active, drop = G.freeze_outside(w, np.asarray(active, float), box)
            if drop:
                Wr = w.reshape(M.K_MAX, M.P_PACKET)
                for j in drop:
                    Wr[j] = M.INACTIVE
                act = jnp.array(active)
                frozen += [(n + 1, j) for j in drop]
        ratios.append(float(ratio))
        rejected.append(int(rej))
        if (n + 1) % per_frame == 0:
            frames.append(np.concatenate([w, active]))
    runtime = time.time() - start
    err = errors(frames)
    err_base = errors(frames0)
    r = {"variant": NAME, "env": VARIANT, "mode": "restart", "eps": eps, "N": N, "k0": k0, "t0": 0.05 * k0,
         "error": err, "error_default": err_base, "gn_ratios": ratios, "discarded_updates": rejected,
         "frozen": frozen, "runtime": runtime, "quad_tag": M.QUAD_TAG}
    with open(OUT, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"{NAME}: from t = {0.05 * k0:.2f}, error " + " ".join(f"{e:.3e}" for e in err[k0:])
          + f" | default " + " ".join(f"{e:.3e}" for e in err_base[k0:])
          + f" | max GN ratio {max(ratios):.2f}, discarded {sum(rejected)}, frozen {len(frozen)}, {runtime:.0f} s",
          flush=True)


LABELS = {"default": "default (faces |y| <= 6, GL 10 / 0.25, sub 0.25, 60 terms)",
          "gamma_ymax inf": "faces |y| >= 1 in closed form",
          "svd_rcond 1e-10": "SVD cutoff 1e-10 (default quadrature)",
          "gamma_nodes 20, gamma_panel 0.125, gamma_ymax inf, sub 0.125, terms 120":
              "faces closed form + GL 20 / 0.125 + sub 0.125, 120 terms"}


def plot_tau(eps=0.0009765625, T=G.T_RUN, out="quadrature_tau_eps0.000976562_T0.4"):
    # error at t = T against tau of the full runs per variant (default: also the runs of the main study)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    runs = {}
    for l in open(OUT):
        r = json.loads(l)
        if r["mode"] == "full" and abs(r["eps"] - eps) < 1e-12 and r["variant"] in LABELS:
            runs.setdefault(r["variant"], {})[r["N"]] = (r["error"][-1], r["runtime"])
    Ns_all = sorted({n for v in runs.values() for n in v})
    main = os.path.join(G.FOLDER, "results_slit_gauss_grid_T0.4_rho0.05.jsonl")
    for l in open(main):
        r = json.loads(l)
        if abs(r["eps"] - eps) < 1e-12 and Ns_all and min(Ns_all) <= r["N"] <= max(Ns_all):
            runs.setdefault("default", {}).setdefault(r["N"], (r["error"][-1], r["runtime"]))
    colors = ["#2a78d6", "#eb6834", "#eda100", "#1baf7a"]
    markers = ["o", "s", "v", "D"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    finite = [e for v in runs.values() for e, _ in v.values() if np.isfinite(e) and e <= 1e3]
    lo, hi = (min(finite) / 1.3, max(finite) * 1.3) if finite else (1e-2, 1)
    top = hi * 1.25
    rows = []
    for i, (name, label) in enumerate(LABELS.items()):
        if name not in runs:
            continue
        Ns = sorted(runs[name])
        tau = np.array([T / n for n in Ns])
        err = np.array([runs[name][n][0] for n in Ns], float)
        ok = np.isfinite(err) & (err <= 1e3)
        ax.loglog(tau[ok], err[ok], color=colors[i], marker=markers[i], ms=7, lw=2, label=label)
        ax.loglog(tau[~ok], np.full((~ok).sum(), top * 1.12 ** i), ls="none", marker="^", ms=9, color=colors[i],
                  label="_blew")
        rows += [(label, n, runs[name][n][0], runs[name][n][1]) for n in Ns]
    ax.plot([], [], ls="none", marker="^", color="0.4", ms=9, label="blew up (NaN or error > 1e3)")
    ax.set_ylim(lo, top * 1.5)
    ax.set_xlabel(r"$\tau = T / N$")
    ax.set_ylabel(f"L2 error at t = {T:g}")
    ax.xaxis.set_minor_formatter(NullFormatter())
    xt = [T / n for n in Ns_all]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{n}" for n in Ns_all], fontsize=8)
    ax.set_xlabel(r"$\tau = 0.4 / N$ (ticks: N)")
    ax.grid(True, which="major", color="0.9", lw=0.6)
    ax.set_title(f"92 packets, linear, rho 0.05, eps = 1/1024: quadrature variants, error at t = {T:g}", fontsize=9)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    path = os.path.join(G.FOLDER, out + ".png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(path)
    print(f"{'variant':60s} {'N':>5s} {'error t=0.4':>12s} {'runtime':>8s}")
    for label, n, e, rt in rows:
        print(f"{label:60s} {n:5d} {e:12.3e} {rt:7.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "plot_tau":
        plot_tau()
        sys.exit()
    if sys.argv[1] == "restart":
        restart(float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == "full":
        m = G.run(float(sys.argv[2]), int(sys.argv[3]))
        r = {"variant": NAME, "env": VARIANT, "mode": "full", "eps": m["eps"], "N": m["N"], "k0": 0, "t0": 0.0,
             "error": m["error"], "gn_ratios": m["gn_ratios"], "discarded_updates": m["discarded_updates"],
             "frozen": m["frozen"], "runtime": m["runtime"], "quad_tag": M.QUAD_TAG}
        with open(OUT, "a") as f:
            f.write(json.dumps(r) + "\n")
