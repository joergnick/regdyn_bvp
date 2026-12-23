import hashlib, json, os, sys, traceback
import numpy as np
from corner_convergence import plot
from corner_network import DEFAULTS, run_and_store
from corner_plateau import take
from experiment import CACHE, HERE, memory_guard
from input_networks import fourier
from network import Network

# How does corner_convergence_gn5 change with smaller networks, and which part of the computational effort can be reduced?
# One simulation of that study (H1(Gamma), tau = 0.005, eps = 1e-5, width 32, depth 4: error 1.9 %), one parameter changed at a time
# usage: python effort.py run|screening|second|frames|table     (results/effort.jsonl; several processes may share the list)
FILE = os.path.join(HERE, "results", "effort.jsonl")


def base(width, depth, residual=False, N=240, alpha=1, seed=0, eps=1e-5, jacobians=5, iterations=5, nodes=2.0):
    n = Network(0, width, depth, "sin").n_params
    c = dict(omega=270, width=width, depth=depth, graded=True, n_interior=int(nodes * n), n_boundary=int(nodes * n / 2), alpha=alpha, N=N,
             eps=eps, refresh=jacobians, max_refresh=jacobians, gauss_steps=iterations, max_rejections=20, seed=seed, node_seed=seed)
    return {**c, "residual": True} if residual else c


def jobs():
    # network (solver of gn5, 2 n nodes), then the solver for the width 24, then the network of the plot with 2 Jacobians
    return [base(24, 4), base(16, 8), base(20, 6), base(28, 3),
            base(24, 4, jacobians=2), base(24, 4, jacobians=1), base(24, 4, jacobians=3, iterations=3), base(24, 4, nodes=1.0),
            base(32, 4, jacobians=2)]


def quick(kind="mlp", width=24, depth=4, features=12, activation="sin", nodes=2.0, **options):
    # screening of parametrizations: the same simulation up to t = 0.6 only
    extra = {"features": features} if kind == "fourier" else {}
    net = {"mlp": Network, "fourier": fourier(features, 1.0), "siren": Network}[kind](0, width, depth, activation)
    c = base(width, depth)
    c.update(T=0.6, N=120, frames=3, n_interior=int(nodes * net.n_params), n_boundary=int(nodes * net.n_params / 2), kind=kind, activation=activation)
    return {**c, **extra, **options}


def screening():
    f = dict(kind="fourier", depth=3, activation="tanh")
    return [quick(**f, sigma_b=1.0), quick("siren", omega0=10.0), quick(**f, sigma_b=2.0), quick("siren", omega0=30.0),
            quick(**f, sigma_b=0.5), quick("fourier", depth=3, sigma_b=1.0), quick(activation="tanh")]


def second():
    # only Fourier features: moving frame, 2 Jacobians, frequencies on a grid (period 3 or 4, the domain has the diameter 2.4), another draw
    f, two = dict(kind="fourier", activation="tanh"), dict(refresh=2, max_refresh=2)
    return frames() + [quick(**f, depth=3, sigma_b=0.5, **two), quick(**f, depth=3, period=3.0), quick(**f, depth=3, period=3.0, **two),
                       quick(**f, depth=3, sigma_b=0.5, seed=1, node_seed=1), quick(**f, width=20, depth=3, features=24, period=3.0),
                       quick(**f, width=20, depth=3, features=24, period=4.0)]


def frames():
    f = dict(kind="fourier", depth=3, activation="tanh", sigma_b=1.0)
    return [quick(**f, frame="common"), quick(**f, frame="own")]


GRID = dict(kind="fourier", activation="tanh", depth=3, period=3.0)  # frequencies (i, j) / 3, |i|, |j| <= 2
CANDIDATES = {  # name: (configuration of `quick`, title); chosen from the screening
    "grid_j2": (quick(**GRID, refresh=2, max_refresh=2), "Fourier features on a grid, 1875 parameters, 2 Jacobians and at most 5 iterations per step"),
    "grid_j5": (quick(**GRID), "Fourier features on a grid, 1875 parameters, at most 5 Gauss-Newton iterations per step"),
}


def convergence(name):
    # corner_convergence_gn5 for a candidate, coarse time steps first; results/convergence_<name>.jsonl
    c = {k: v for k, v in CANDIDATES[name][0].items() if k not in ("T", "frames")}
    return [dict(c, alpha=a, N=N, eps=e) for N in (30, 60, 120, 240, 480) for e in (1e-4, 1e-5) for a in (0, 1)]


def runs():
    return [json.loads(l) for l in open(FILE)] if os.path.exists(FILE) else []


def table():
    groups = {}
    for r in runs():
        c = {**DEFAULTS, **r["config"]}
        key = (r["n_params"], c["width"], c["depth"], c["residual"], c["N"], c["eps"], c["refresh"], c["gauss_steps"], c["n_interior"])
        groups.setdefault(key, {0: [], 1: []})[c["alpha"]].append(r)
    print("  n     w  d res  N   eps    J GN nodes | L2: network part of the error at T per seed | H1 | seconds per step L2, H1")
    for k, g in sorted(groups.items(), reverse=True):
        e = lambda a: " ".join("%5.1f" % (100 * r["error_projection"][-1]) for r in g[a])
        s = lambda a: "%.2f" % np.median([np.median(r["steps"]["seconds"]) for r in g[a]]) if g[a] else "-"
        print("%5d %3d %2d %d %4d %.0e %d %2d %5d | %-20s | %-20s | %s %s" % (*k, e(0), e(1), s(0), s(1)))


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table()
        sys.exit()
    memory_guard()
    name = sys.argv[2] if len(sys.argv) > 2 else None
    if name:  # python effort.py convergence <name>
        FILE = os.path.join(HERE, "results", f"convergence_{name}.jsonl")
    for c in convergence(name) if name else {"run": jobs, "screening": screening, "second": second, "frames": frames}[sys.argv[1]]():
        claim = os.path.join(CACHE, "claim_effort_" + hashlib.md5(json.dumps(c, sort_keys=True).encode()).hexdigest()[:10])
        if any(r["config"] == c for r in runs()) or not take(claim):
            continue
        try:
            run_and_store(c, FILE)
            if name:
                plot("candidate", FILE, f"convergence_{name}", CANDIDATES[name][1])
        except Exception:
            print(json.dumps(c))
            traceback.print_exc()
        finally:
            os.remove(claim)
    print("stage finished", flush=True)
