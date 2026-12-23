import json
import os
import re
import subprocess
import sys
import time

import numpy as np

# Convergence study of schroedinger_2d_slit_gauss_grid (92 packets: GRID_CHECKER=1, GN 2 iterations with the Jacobian
# recomputed every iteration, SVD solver, discarded non-finite updates, square walls, exterior integrals) up to
# T = 0.4: N in NS, eps in EPSS; at most JOBS runs in parallel (nice, caffeinate -i); then the convergence plots of
# the error at T (vs tau per eps, vs eps per N) and a table with the runtimes, redrawn after every finished run
# (convergence_grid92_T0.4.png, convergence_grid92_T0.4_table.txt) and every 10 min with the errors of the runs in
# progress (frames reached so far, open markers); a status line every 10 min in LOGS/status.log; single-threaded jobs.
# usage: python convergence_slit_grid.py run | plot

HERE = os.path.dirname(os.path.abspath(__file__))
T = 0.4
# GRID_NS, GRID_EPSS (comma separated) override the step numbers and regularization parameters
NS = tuple(int(v) for v in os.environ.get("GRID_NS", "80,160,320,640,1280,2560").split(","))
EPSS = tuple(float(v) for v in os.environ.get("GRID_EPSS", "1e-2,5e-3,2.5e-3,1.25e-3,6.25e-4,3.125e-4").split(","))
JOBS = int(os.environ.get("JOBS", 4))
THREADS = dict(XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")  # one thread per job
RHO = float(os.environ.get("GRID_RHO", 0.5))  # lower bound of Re alpha of all packets
SUFFIX = "" if RHO == 0.5 else f"_rho{RHO:g}"
# ADAPT_SVD_RCOND (default 1e-12): SVD cutoff of the Gauss-Newton solves, own results file *_rc<value>.jsonl
RCOND = float(os.environ.get("ADAPT_SVD_RCOND", 1e-12))
SUFFIX += "" if RCOND == 1e-12 else f"_rc{RCOND:g}"
ENV = dict(os.environ, **THREADS, GRID_CHECKER="1", GRID_GN="2", GRID_SOLVER="svd", GRID_VOLUME="exterior", GRID_T=str(T),
           GRID_RHO=str(RHO))
OUT = os.path.join(HERE, "2d_plots", "grid")
LOGS = os.path.join(OUT, f"logs_convergence_T0.4{SUFFIX}")
RESULTS = os.path.join(OUT, f"results_slit_gauss_grid_T{T:g}{SUFFIX}.jsonl")
STATUS = os.path.join(LOGS, "status.log")  # every STATUS_EVERY s: running jobs, load average, results so far
STATUS_EVERY = 600
DIVERGED = 1e3  # plots: a point is "diverged" if its error is > DIVERGED or non-finite


class External:
    # a run started by an earlier launcher (still running): poll() like subprocess.Popen
    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        try:
            os.kill(self.pid, 0)
            return None
        except ProcessLookupError:
            self.returncode = "?"
            return self.returncode


def grid_runs():
    # pid -> (eps, N, rho, rcond) of the python processes 'schroedinger_2d_slit_gauss_grid.py run eps N' on the machine
    # (rho and the SVD cutoff from their environment: GRID_RHO, default 0.5, ADAPT_SVD_RCOND, default 1e-12)
    out = subprocess.run(["ps", "-AEww", "-o", "pid=,command="], capture_output=True, text=True).stdout
    runs = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[1].endswith("python") and parts[2].endswith("schroedinger_2d_slit_gauss_grid.py") \
                and parts[3] == "run":
            m = re.search(r"\bGRID_RHO=([0-9.eE+-]+)", line)
            rc = re.search(r"\bADAPT_SVD_RCOND=([0-9.eE+-]+)", line)
            runs[int(parts[0])] = (float(parts[4]), int(parts[5]), float(m.group(1)) if m else 0.5,
                                   float(rc.group(1)) if rc else 1e-12)
    return runs


def external_runs():
    # (eps, N) -> pid of the runs of this study (same RHO) already on the machine (started by an earlier launcher)
    return {(e, n): pid for pid, (e, n, rho, rc) in grid_runs().items() if rho == RHO and rc == RCOND}


def run_all():
    os.makedirs(LOGS, exist_ok=True)
    done = set()
    if os.path.exists(RESULTS):
        done = {(r["eps"], r["N"]) for r in map(json.loads, open(RESULTS))}
    running = {key: External(pid) for key, pid in external_runs().items()}  # (eps, N) -> process
    jobs = [(e, n) for n in NS for e in EPSS if (e, n) not in done and (e, n) not in running]
    last_status = 0.0

    def poll():
        # finished runs: replot (convergence plot, table); every STATUS_EVERY s a status line (machine in use?)
        nonlocal last_status
        for key, p in list(running.items()):
            if p.poll() is not None:
                del running[key]
                print(f"{time.strftime('%H:%M:%S')} finished eps {key[0]:g}, N {key[1]} (exit {p.returncode})",
                      flush=True)
                try:
                    plot(quiet=True)
                except Exception as exc:  # partial results: never stop the study for a plot
                    print(f"plot failed: {exc}", flush=True)
        if time.time() - last_status >= STATUS_EVERY:
            last_status = time.time()
            try:
                plot(quiet=True)  # with the errors of the runs in progress
            except Exception as exc:
                print(f"plot failed: {exc}", flush=True)
            n_done = sum(1 for _ in open(RESULTS)) if os.path.exists(RESULTS) else 0
            with open(STATUS, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} running {len(running)} "
                        f"{sorted(running)} | load {os.getloadavg()[0]:.1f} | results {n_done}/{len(NS) * len(EPSS)}"
                        "\n")

    for e, n in jobs:
        # all grid runs on the machine (also other studies) count; the own ones also before they appear in ps
        while max(len(running), len(grid_runs())) >= JOBS:
            poll()
            time.sleep(5)
        log = open(os.path.join(LOGS, f"eps{e:g}_N{n}.log"), "w")
        running[e, n] = subprocess.Popen(["caffeinate", "-ims", "nice", "-n", "10", sys.executable,
                                          os.path.join(HERE, "schroedinger_2d_slit_gauss_grid.py"), "run", str(e),
                                          str(n)], env=ENV, stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
        print(f"{time.strftime('%H:%M:%S')} started eps {e:g}, N {n}", flush=True)
    while running:
        poll()
        time.sleep(5)
    with open(STATUS, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} study finished\n")


def plot_results(results, T, out_prefix, title, quiet=False, epss=None):
    # convergence plots of a results file: error vs tau at t = 0.1, 0.2, 0.3, T (one curve per eps) and error vs eps
    # at T (one curve per N); a table of all errors (every 0.05), discarded updates and runtimes
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = {(r["eps"], r["N"]): r for r in map(json.loads, open(results))} if os.path.exists(results) else {}
    # runs in progress: errors of the frames so far (schroedinger_2d_slit_gauss_grid.write_partial), open markers
    partial_dir = os.path.join(os.path.dirname(results), "partial")
    prefix = os.path.basename(results)[:-6] + "_grid"  # + the tag of the run (grid<packets>_...)
    if os.path.isdir(partial_dir):
        for name in sorted(os.listdir(partial_dir)):
            if name.startswith(prefix) and name.endswith(".json"):
                try:
                    r = json.load(open(os.path.join(partial_dir, name)))
                except (OSError, ValueError):
                    continue
                if (r["eps"], r["N"]) not in runs:
                    runs[r["eps"], r["N"]] = r
    requested = epss
    if epss is not None:  # only these regularization parameters
        runs = {k: r for k, r in runs.items() if any(abs(k[0] - e) <= 1e-9 * e for e in epss)}
    if not runs:
        return
    epss, ns = sorted({k[0] for k in runs}, reverse=True), sorted({k[1] for k in runs})

    def err(r, t):
        # error at t; nan: not reached yet (run in progress); inf: diverged (error > DIVERGED or non-finite)
        i = int(round(t / 0.05))
        if i >= len(r["error"]):
            return np.nan
        e = r["error"][i]
        return e if np.isfinite(e) and e <= DIVERGED else np.inf

    # colors fixed by the requested eps (position in the given epss) and by N: they do not change while runs arrive
    order = sorted(requested, reverse=True) if requested is not None else epss
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    eps_color = {e: cycle[min(range(len(order)), key=lambda j: abs(order[j] - e) / e) % len(cycle)] for e in epss}
    n_color = {n: cycle[j % len(cycle)] for j, n in enumerate(ns)}

    def curve(ax, xs, keys, t, marker, label, color=None):
        # finite errors as a line, runs in progress additionally with large open markers; diverged runs are
        # returned and drawn just below the upper border once the y limits are known
        v = np.array([err(runs[k], t) for k in keys])
        line, = ax.loglog(xs, np.where(np.isfinite(v), v, np.nan), marker=marker, ms=4, label=label, color=color)
        part = [j for j, k in enumerate(keys) if runs[k].get("partial") and np.isfinite(v[j])]
        ax.loglog([xs[j] for j in part], v[part], ls="none", marker=marker, ms=9, mfc="none", color=line.get_color())
        return [(xs[j], line.get_color(), bool(runs[k].get("partial"))) for j, k in enumerate(keys) if np.isinf(v[j])]

    times = [t for t in (0.1, 0.2, 0.3) if t < T - 1e-9] + [T]
    fig, axes = plt.subplots(1, len(times) + 1, figsize=(4.6 * (len(times) + 1), 4.4))
    diverged = {ax: [] for ax in axes}
    for ax, t in zip(axes, times):
        for e in epss:
            n_ = [n for n in ns if (e, n) in runs]
            diverged[ax] += curve(ax, [T / n for n in n_], [(e, n) for n in n_], t, "o", f"eps {e:g}", eps_color[e])
        ax.set(xlabel="tau", ylabel="L2 error", title=f"error vs tau at t = {t:g}")
    for n in ns:
        e_ = [e for e in epss if (e, n) in runs]
        diverged[axes[-1]] += curve(axes[-1], e_, [(e, n) for e in e_], T, "s", f"N {n}", n_color[n])
    axes[-1].set(xlabel="eps", ylabel="L2 error", title=f"error vs eps at t = {T:g}")
    tau_ref = np.array([T / ns[-1], T / ns[0]])
    for ax, t in zip(axes, times):  # slope 2 guide
        y = [err(runs[e, n], t) for (e, n) in runs]
        y = [v for v in y if np.isfinite(v)]
        if y:
            ax.loglog(tau_ref, min(y) * (tau_ref / tau_ref[0]) ** 2, "k:", lw=1, label="_guide")
    for ax in axes:
        # y range from the finite errors (not the slope guide); diverged runs as triangles in a band above them,
        # several at the same x one above the other
        vals = [v for line in ax.get_lines() if line.get_label() != "_guide" for v in line.get_ydata()
                if np.isfinite(v) and v > 0]
        if not vals:
            continue
        lo, top = min(vals) / 1.5, max(vals) * 1.5
        step = (top / lo) ** 0.07  # spacing of the stacked triangles (log scale)
        stacked = {}
        for x, color, partial in diverged[ax]:
            k = stacked[x] = stacked.get(x, -1) + 1
            ax.loglog([x], [top * step ** (k + 1)], ls="none", marker="^", ms=9 if partial else 7, color=color,
                      mfc="none" if partial else color)
        ax.set_ylim(lo, top * step ** (max(stacked.values(), default=-1) + 2))
        # after the last loglog (it resets the formatters): no overlapping minor tick labels
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(title + f"; triangles at the top: diverged (error > {DIVERGED:g} or non-finite), dotted: slope 2, large open "
                 "markers: runs in progress (frames reached so far)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_prefix + ".png", dpi=100)
    plt.close(fig)
    lines = [f"{'eps':>9} {'N':>5} | " + " ".join(f"t={t:.2f}".rjust(9) for t in np.arange(0, T + 1e-9, 0.05))
             + " | discarded | runtime"]
    for (e, n), r in sorted(runs.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        if r.get("partial"):
            lines.append(f"{e:>9g} {n:>5} | " + " ".join(f"{v:9.2e}" for v in r["error"])
                         + f" | running: step {r['steps']}/{n}, {r['runtime']:.0f} s so far")
            continue
        lines.append(f"{e:>9g} {n:>5} | " + " ".join(f"{v:9.2e}" for v in r["error"])
                     + f" | {sum(r.get('discarded_updates', [])):9d} | {r['runtime']:.0f} s")
    with open(out_prefix + "_table.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    if not quiet:
        print(out_prefix + ".png")
        print("\n".join(lines))


def plot_single_eps(results, eps, T, out_prefix, title, quiet=False, reference=None, label=None):
    # one regularization parameter: error at t = T vs tau; diverged points (error > DIVERGED or non-finite) as
    # triangles above the data; reference = (results file, label): its finished runs in gray for comparison
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = {}
    if os.path.exists(results):
        runs = {r["N"]: r for r in map(json.loads, open(results)) if abs(r["eps"] - eps) <= 1e-9 * eps}
    partial_dir = os.path.join(os.path.dirname(results), "partial")
    prefix = os.path.basename(results)[:-6] + "_grid"  # + the tag of the run (grid<packets>_...)
    if os.path.isdir(partial_dir):
        for name in sorted(os.listdir(partial_dir)):
            if name.startswith(prefix) and name.endswith(".json"):
                try:
                    r = json.load(open(os.path.join(partial_dir, name)))
                except (OSError, ValueError):
                    continue
                if abs(r["eps"] - eps) <= 1e-9 * eps and r["N"] not in runs:
                    runs[r["N"]] = r
    if not runs:
        return
    # error at t = T vs the time step size tau = T / N (finished runs; runs in progress have not reached T)
    ns = [n for n in sorted(runs) if len(runs[n]["error"]) > int(round(T / 0.05))]
    if not ns:
        return
    tau = np.array([T / n for n in ns])
    e = np.array([runs[n]["error"][int(round(T / 0.05))] for n in ns], float)
    ok = np.isfinite(e) & (e <= DIVERGED)
    ref = None
    if reference is not None and os.path.exists(reference[0]):
        rr = {r["N"]: r for r in map(json.loads, open(reference[0])) if abs(r["eps"] - eps) <= 1e-9 * eps}
        rn = sorted(n for n in rr if len(rr[n]["error"]) > int(round(T / 0.05)))
        if rn:
            ref = (np.array([T / n for n in rn]), np.array([rr[n]["error"][int(round(T / 0.05))] for n in rn], float))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.loglog(tau[ok], e[ok], marker="o", ms=5, color="tab:brown", label=label or f"eps = {eps:g}")
    for x, y, n in zip(tau[ok], e[ok], np.array(ns)[ok]):
        ax.annotate(f"{n}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    finite = list(e[ok]) + ([] if ref is None else list(ref[1][np.isfinite(ref[1]) & (ref[1] <= DIVERGED)]))
    lo, top = (min(finite) / 1.5, max(finite) * 1.5) if finite else (0.01, 1.0)
    y_div = top * (top / lo) ** 0.08
    if ref is not None:
        rok = np.isfinite(ref[1]) & (ref[1] <= DIVERGED)
        ax.loglog(ref[0][rok], ref[1][rok], marker="o", ms=5, color="0.6", mfc="none", lw=1, label=reference[1])
        ax.loglog(ref[0][~rok], np.full((~rok).sum(), y_div * (top / lo) ** 0.04), ls="none", marker="^", ms=7,
                  color="0.6", mfc="none", label=reference[1] + ": diverged")
    if (~ok).any():
        ax.loglog(tau[~ok], np.full((~ok).sum(), y_div), ls="none", marker="^", ms=8, color="tab:brown",
                  label=f"diverged (error > {DIVERGED:g} or non-finite)")
        for x, n in zip(tau[~ok], np.array(ns)[~ok]):
            ax.annotate(f"{n}", (x, y_div), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7)
    ax.set_ylim(lo, y_div * (top / lo) ** 0.1)
    ax.set(xlabel="tau", ylabel=f"L2 error at t = {T:g}")
    ax.set_title(title + f", eps = {eps:g}, t = {T:g}", fontsize=9)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.text(0.5, 0.005, "labels: number of time steps N", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_prefix + ".png", dpi=110)
    plt.close(fig)
    if not quiet:
        print(out_prefix + ".png")


def plot(quiet=False):
    if len(EPSS) == 1:  # one regularization parameter: error at t = T vs tau
        base = SUFFIX.replace(f"_rc{RCOND:g}", "")
        reference = None if RCOND == 1e-12 else (os.path.join(OUT, f"results_slit_gauss_grid_T{T:g}{base}.jsonl"),
                                                 "SVD cutoff 1e-12 (earlier runs)")
        plot_single_eps(RESULTS, EPSS[0], T, os.path.join(OUT, f"convergence_grid92_T{T:g}{SUFFIX}_eps{EPSS[0]:g}"),
                        f"slit, 92 Gaussians x linear polynomials, GN 2, SVD cutoff {RCOND:g}, Re alpha >= {RHO:g}",
                        quiet, reference=reference, label=f"SVD cutoff {RCOND:g}")
        return
    plot_results(RESULTS, T, os.path.join(OUT, f"convergence_grid92_T{T:g}{SUFFIX}"),
                 "slit, square walls, 92 Gaussians x linear polynomials on a fixed grid, exterior integrals, GN 2, SVD "
                 f"cutoff {RCOND:g}, Re alpha >= {RHO:g}", quiet, epss=EPSS)


def plot_paper(results=RESULTS, out=None, epss=EPSS, ylim=(3e-2, 40), top=5.0, xlim=None, diverged=True, ms=7):
    # paper figure (style of schroedinger_2d_box.plots): error at t = T vs tau, one line per eps (legend
    # eps = 2^{-2k}), greys light (large eps) to black (small eps), open markers; diverged runs (error > DIVERGED or
    # non-finite) as filled markers at the height top; pdf and png, no title
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 22,
                         "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}"})
    out = out or os.path.join(OUT, f"convergence_grid92_T{T:g}{SUFFIX}_tau_paper")
    runs = {}
    for line in open(results):
        r = json.loads(line)
        runs[(round(r["eps"], 12), r["N"])] = r["error"][-1]  # the last run counts
    lines = sorted({e for e, _ in runs if any(abs(e - x) < 1e-12 for x in epss)}, reverse=True)
    markers = ["s", "o", "x", "*", "D", "v", "^", "P"]
    colors = plt.cm.Greys(np.linspace(0.35, 1.0, len(lines)))
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    taus_all = []
    for i, eps in enumerate(lines):
        Ns = sorted(n for e, n in runs if e == eps)
        tau = np.array([T / n for n in Ns])
        err = np.array([runs[(eps, n)] for n in Ns], float)
        ok = np.isfinite(err) & (err <= DIVERGED)
        k = int(round(-np.log2(eps) / 2))
        label = rf"$\varepsilon = 2^{{{-2 * k}}}$" if abs(eps - 2.0 ** (-2 * k)) < 1e-12 * eps else rf"$\varepsilon = {eps:g}$"
        ax.loglog(tau[ok], err[ok], marker=markers[i], color=colors[i], ms=ms, mfc="none", label=label)
        if diverged:
            ax.plot(tau[~ok], np.full(int((~ok).sum()), top), markers[i], color=colors[i], ms=7, alpha=0.6)
        taus_all += list(tau)
    taus = np.array(sorted(set(taus_all)))
    ax.loglog(taus, 0.08 * (taus / 0.01) ** 2, "k--", lw=1, label=r"$\mathcal{O}(\tau^2)$")
    ax.set_xlabel(r"time step $\tau$")
    ax.set_title("Time convergence plot")
    ax.set_ylim(*ylim)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())  # no labels at the minor ticks (overlap)
    ax.grid(True, which="major", alpha=0.3)
    ax.set_ylabel(r"$\|u_N - u(T)\|_{L^2(\Omega)}$")
    ax.legend(fontsize=19, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.6)
    fig.tight_layout()
    fig.savefig(out + ".pdf", bbox_inches="tight")
    fig.savefig(out + ".png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(out + ".pdf")


if __name__ == "__main__":
    if sys.argv[1] == "paper":
        plot_paper(*sys.argv[2:3])
        sys.exit()
    {"run": run_all, "plot": plot}[sys.argv[1]]()
