import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

# Time-step convergence of ONE Gaussian packet times Chebyshev polynomials of total degree DEG = 0, ..., 4 for the
# complete wall x >= 0, eps = 1e-3, error after one reflection (T = pi: the reflected exact packet is back at
# (-4, 0) at rest). Same setup as single_packet_wall.py (u_0 = Gaussian at rest at (-4, 0), sigma_y = 1.5, x-width
# sigma_0 = sqrt(DELTA) / s, LM fit of u_0 from a plain Gaussian start; the fits are shared with that script).
# Error: ||u_h(T) - u(T)||_L2(x<0) / ||u(0)||_L2(x<0), midpoint rule h = 0.025 on [-14, 0] x [-10, 10].
#     python wall_h_convergence.py all          python wall_h_convergence.py run S DEG N
#     python wall_h_convergence.py plot
import single_packet_wall as spw

EPS = 1e-3
T = np.pi
FRAMES = 64
NS = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
SS = spw.SS
DEGS = (0, 1, 2, 3, 4)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "wall", "plots", "h_convergence")
H = 0.025
GX = np.arange(-14.0 + H / 2, 0.0, H)
GY = np.arange(-10.0 + H / 2, 10.0, H)


def run_file(s, deg, n, cache):
    return os.path.join(cache, "runs", "wall_h_convergence",
                        f"d{os.environ['MINI_DELTA']}_s{s:g}_deg{deg}_N{n}_eps{EPS:g}_T{T:.4f}.pickle")


def run(s, deg, n):
    os.environ["MINI_INIT"] = spw.fit_name(s, deg)
    import problem
    import gauss_packets as g
    with open(os.path.join(problem.CACHE, spw.fit_name(s, deg) + ".pickle"), "rb") as f:
        fit_error = pickle.load(f)["errors"][-1]
    assert g.K_MAX == 1 and g.DEG == deg
    g.FRAME_DT = T / FRAMES
    frames, ratios, runtime = g.run(EPS, n, T)
    times = g.FRAME_DT * np.arange(len(frames))
    X, Y = np.meshgrid(GX, GY, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()])
    norm0 = np.sqrt(np.sum(np.abs(spw.exact_wall_s(X, Y, 0.0, s)) ** 2)) * H
    err = []
    for t, fr in zip(times, frames):
        if not np.all(np.isfinite(fr)):
            err.append(np.nan)
            continue
        u = g.evaluate(fr, pts).reshape(X.shape)
        err.append(float(np.sqrt(np.sum(np.abs(u - spw.exact_wall_s(X, Y, t, s)) ** 2)) * H / norm0))
    path = run_file(s, deg, n, problem.CACHE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"s": s, "deg": deg, "eps": EPS, "N": n, "T": T, "fit_error": fit_error, "times": times,
                     "frames": frames, "gn_ratios": ratios, "runtime": runtime, "rel_error": err, "norm0": norm0,
                     "n_real": g.N_REAL, "nz": g.NZ, "nb": g.NB}, f)
    print(json.dumps({"s": s, "deg": deg, "N": n, "runtime": runtime, "rel_error_T": err[-1]}), flush=True)


def run_all():
    import problem
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
               OMP_NUM_THREADS="1")
    log = os.path.join(OUT, "logs")
    os.makedirs(log, exist_ok=True)

    def launch(jobs, width):
        running = []
        for args, name in jobs:
            while len([p for p in running if p.poll() is None]) >= width:
                time.sleep(2)
            running.append(subprocess.Popen(["caffeinate", "-i", sys.executable, args[0]] + args[1:], env=env,
                                            stdout=open(os.path.join(log, name + ".log"), "w"), stderr=subprocess.STDOUT))
        for p in running:
            p.wait()

    launch([([spw.__file__, "fit", str(s), str(d)], f"fit_s{s:g}_deg{d}") for s in SS for d in DEGS
            if not os.path.exists(os.path.join(problem.CACHE, spw.fit_name(s, d) + ".pickle"))], 10)
    # the longest runs first
    launch([([__file__, "run", str(s), str(d), str(n)], f"run_s{s:g}_deg{d}_N{n}") for n in NS[::-1] for d in DEGS[::-1]
            for s in SS if not os.path.exists(run_file(s, d, n, problem.CACHE))], 10)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import problem
    os.makedirs(OUT, exist_ok=True)
    runs = {}
    for s in SS:
        for d in DEGS:
            for n in NS:
                p = run_file(s, d, n, problem.CACHE)
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        runs[s, d, n] = pickle.load(f)
    sq = np.sqrt(problem.DELTA)
    colors = {0.5: "#1f77b4", 1.0: "#2ca02c", 2.0: "#ff7f0e", 4.0: "#d62728"}
    markers = {0: "o", 1: "s", 2: "^", 3: "D", 4: "v"}
    styles = {0: "-", 1: "--", 2: "-.", 3: ":", 4: (0, (5, 1, 1, 1, 1, 1))}
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for s in SS:
        for d in DEGS:
            ns = [n for n in NS if (s, d, n) in runs]
            if not ns:
                continue
            tau = [T / n for n in ns]
            e = [runs[s, d, n]["rel_error"][-1] for n in ns]
            ax.loglog(tau, e, color=colors[s], ls=styles[d], marker=markers[d], ms=5, lw=1.4,
                      label=rf"$\sigma_c = {s * sq:.2f}$, degree {d}")
    ax.set_xlabel(r"$\tau = T / N$")
    ax.set_ylabel(r"$\|u_h(T) - u(T)\|_{L^2(x<0)} \;/\; \|u(0)\|_{L^2(x<0)}$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title(rf"one Gaussian packet $\times$ polynomial, wall $x \geq 0$, $\delta = {problem.DELTA:g}$, "
                 rf"$T = \pi$ (after one reflection), $\varepsilon = {EPS:g}$" + "\n"
                 rf"colour: x-width at the contact $\sigma_c = s\sqrt{{\delta}}$; line/marker: polynomial degree; "
                 f"GN {problem.GN_STEPS}, Jacobian every iteration", fontsize=9)
    fig.tight_layout()
    out = os.path.join(OUT, f"h_convergence_d{problem.DELTA:g}_eps{EPS:g}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(out)
    pdir = os.path.join(OUT, "parameters")
    os.makedirs(pdir, exist_ok=True)
    for (s, d, n), r in runs.items():  # all parameters over time (Re / Im)
        W = np.array(r["frames"])[:, :-1]
        t = r["times"]
        nr, nz = r["n_real"], r["nz"]
        names = ["a_x", "a_y", "b_x", "b_y", "g_x", "g_y"] + ["p_x", "p_y", "zeta"] + [f"c_{k}" for k in range(r["nb"])]
        fig, axes = plt.subplots(2, len(names), figsize=(2.0 * len(names), 4.2), sharex=True)
        for k, nm in enumerate(names):
            axes[0, k].plot(t, W[:, k])
            axes[0, k].set_title(f"Re {nm}" if k >= nr else nm, fontsize=8)
            if k >= nr:
                axes[1, k].plot(t, W[:, nz + k], color="C1")
                axes[1, k].set_title(f"Im {nm}", fontsize=8)
            else:
                axes[1, k].axis("off")
            for a in axes[:, k]:
                a.axvline(np.pi / 2, color="0.6", lw=0.8, ls="--")
                a.tick_params(labelsize=6)
        fig.suptitle(rf"parameters, $\sigma_c = {s * sq:.2f}$, degree {d}, N = {n}, eps = {EPS:g}", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(pdir, f"parameters_s{s:g}_deg{d}_N{n}.png"), dpi=70)
        plt.close(fig)
    print(f"{'deg':>3} {'sigma_c':>7} {'fit err':>8} | " + " ".join(f"{'N=' + str(n):>9}" for n in NS) + " | runtimes [s]")
    for d in DEGS:
        for s in SS:
            row = [runs.get((s, d, n)) for n in NS]
            fe = next((r["fit_error"] for r in row if r), np.nan)
            print(f"{d:>3} {s * sq:>7.2f} {fe:>8.1e} | "
                  + " ".join(f"{r['rel_error'][-1]:>9.3e}" if r else f"{'-':>9}" for r in row) + " | "
                  + " ".join(f"{r['runtime']:.0f}" if r else "-" for r in row))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        os.environ["MINI_DEG"] = sys.argv[3]
        run(float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "all":
        run_all()
    elif mode == "plot":
        plot()
