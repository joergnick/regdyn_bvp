import argparse
import json
import os
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description="Convergence study of corner_convergence_gn5 on a GPU with at most 10 Gauss-Newton iterations per step")
parser.add_argument("--out", default=os.path.join(HERE, "..", "results", "gpu_gn10"), help="folder for all results")
parser.add_argument("--cpu", action="store_true", help="allow to run without a GPU (for tests)")
parser.add_argument("--list", action="store_true", help="only show the runs and their state")
parser.add_argument("--evaluate", action="store_true", help="only evaluate runs again whose time integration is finished")
parser.add_argument("--N", type=int, nargs="*", default=[30, 60, 120, 240, 480])
parser.add_argument("--eps", type=float, nargs="*", default=[1e-4, 1e-5])
parser.add_argument("--alpha", type=int, nargs="*", default=[0, 1], help="0: L2(Gamma), 1: H1(Gamma)")
parser.add_argument("--seed", type=int, nargs="*", default=[0], help="seed of the network and of the nodes")
parser.add_argument("--width", type=int, default=32, help="width of the network (for tests; not in the figure)")
parser.add_argument("--iterations", type=int, default=10, help="Gauss-Newton iterations per step")
parser.add_argument("--chunks", type=int, default=4, help="parts of the nodes for J^T J (more: less memory)")
parser.add_argument("--frames", type=int, default=30, help="output times for the errors, a divisor of all N")
parser.add_argument("--checkpoint", type=float, default=60, help="seconds between two checkpoints")
parser.add_argument("--steps", type=int, default=None, help="stop every run after this number of steps (for tests; it can be continued)")
options = parser.parse_args()
options.out = os.path.abspath(options.out)
os.environ.setdefault("REGDYN_CACHE", os.path.join(options.out, "cache"))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]

import numpy as np
import jax
from jax import numpy as jnp

from integrator_gpu import TRACE, MidpointWaveGPU
from corner_network import DEFAULTS, SectorSampler, problem, reference
from environment import report, watch
from geometry import WaveSpeed
from integrator import fit_krylov
from network import Network

# Pulse that runs into a 270 degree corner, sine network with 3363 parameters, L2(Gamma) and H1(Gamma). Everything of a run is in <out>/runs/<name>:
#   state.npz    parameters after every step, information on every step and on every attempted Gauss-Newton update; checkpoint, from which an interrupted run is continued exactly
#   fields.npz   (p, v) at the nodes of the reference solution at all output times
#   result.json  configuration, errors, trace norms and the information on the steps; its presence means: finished
# <out>/summary.jsonl: all results in the format of ../results/corner_convergence_gn5.jsonl, for plots.py. Fast runs first.


def configurations():
    out = [dict(omega=270, width=options.width, graded=True, n_interior=7000, n_boundary=3500, alpha=a, N=N, eps=e, refresh=options.iterations, gauss_steps=options.iterations,
                max_refresh=options.iterations, max_rejections=20, **(dict(seed=s, node_seed=s) if s else {}), frames=options.frames)
           for s in options.seed for N in options.N for e in options.eps for a in options.alpha]
    return sorted(out, key=lambda c: (c.get("seed", 0), c["N"]))


def folder(c):
    return os.path.join(options.out, "runs", f"{('L2', 'H1')[c['alpha']]}_N{c['N']}_eps{c['eps']:.0e}_gn{c['gauss_steps']}_seed{c.get('seed', 0)}" + (f"_width{c['width']}" if c["width"] != 32 else ""))


def write(file, save):
    # complete files only, also if the job is killed while writing
    part = os.path.join(os.path.dirname(file), "part_" + os.path.basename(file))
    save(part)
    os.replace(part, file)


def write_json(file, data):
    def save(part):
        with open(part, "w") as f:
            json.dump(data, f)
    write(file, save)


def initial_parameters(c, network, u0):
    # seed 0: the parameters of corner_convergence_gn5; otherwise fitted here (on the CPU, slow) and stored
    name = f"fit_width{c['width']}_depth{c['depth']}_seed{c['seed']}.npz"
    for file in (os.path.join(HERE, "data", name), os.path.join(options.out, name)):
        if os.path.exists(file):
            d = np.load(file)
            return d["params"], float(d["error"])
    print("  fit of the initial value", flush=True)
    params, error = fit_krylov(network, u0, WaveSpeed(), SectorSampler(np.radians(c["omega"]), c["R"], max(1500, network.n_params), 800, seed=1), 2, c["seed"], c["scale_x"],
                               iterations=c["fit_iterations"], verbose=True, time_limit=7200)
    if error > 1e-3:
        raise RuntimeError(f"initial fit failed: relative error {error:.2e}")
    write(file, lambda part: np.savez(part, params=params, error=error))
    return params, error


def generators(scheme):
    return [s.rng for s in (scheme.sampler, scheme.check_sampler)]


def integrate(config, path):
    # all time steps; True if finished (or blown up)
    c = {**DEFAULTS, **config}
    omega, _, u0 = problem(c)
    network = Network(0, c["width"], c["depth"], c["activation"])
    params, fit_error = initial_parameters(c, network, u0)
    sampler = SectorSampler(omega, c["R"], c["n_interior"], c["n_boundary"], seed=c["node_seed"], graded=c["graded"])
    scheme = MidpointWaveGPU(network, params, WaveSpeed(), sampler, c["eps"], c["gauss_steps"], c["refresh"], c["alpha"], 1.0, beta=c["beta"],
                             max_rejections=c["max_rejections"], max_refresh=c["max_refresh"], chunks=options.chunks)
    file, tau, N = os.path.join(path, "state.npz"), c["T"] / c["N"], c["N"]
    thetas, steps, attempts, starts = [np.asarray(params)], [], [], 1
    if os.path.exists(file):
        d = np.load(file)
        k = int(d["done"])
        thetas, steps, attempts, starts = list(d["params"][:k + 1]), json.loads(str(d["steps"])), list(d["attempts"]), int(d["starts"]) + 1
        scheme.params, scheme.mu = jnp.array(thetas[-1]), float(d["mu"])
        for g, state in zip(generators(scheme), json.loads(str(d["generators"]))):
            g.bit_generator.state = state
        if k == N or steps[-1]["failed"]:
            return True
        print(f"  continued after step {k}/{N}", flush=True)

    def store(part):
        np.savez(part, params=np.array(thetas), done=len(steps), steps=json.dumps(steps), attempts=np.array(attempts), attempt_columns=TRACE, mu=float(scheme.mu),
                 generators=json.dumps([g.bit_generator.state for g in generators(scheme)]), fit_error=fit_error, starts=starts, config=json.dumps(config))
    saved, first, end = time.time(), len(steps), min(N, options.steps or N)
    while len(steps) < end:
        begin = time.time()
        info, trace = scheme.advance(tau)
        theta = np.asarray(scheme.params)
        info["failed"] = bool(info["failed"]) or not np.all(np.isfinite(theta))
        info["seconds"], info["compiled"] = time.time() - begin, len(steps) == first  # the first step after a start contains the compilation
        thetas.append(theta), steps.append(info), attempts.append(trace)
        k = len(steps)
        if k % max(1, N // 30) == 0 or k == first + 1 or info["failed"]:
            print(f"  step {k}/{N}, t = {k * tau:.3f}, {info['seconds']:.2f} s, defect {info['defect']:.2e}, on other nodes {info['check']:.2e}, GN {info['gn']:.0f}, "
                  f"rejected {info['rejected']:.0f}, mu {info['mu']:.0e}" + (" FAILED" if info["failed"] else ""), flush=True)
        if time.time() - saved > options.checkpoint or k == end or info["failed"]:
            write(file, store)
            saved = time.time()
        if info["failed"]:
            return True
    return len(steps) == N


def evaluate(config, path):
    # errors at all output times, as corner_network.run, and their parts in p, v and v within 0.1 of the corner
    c = {**DEFAULTS, **config}
    d, N, frames = np.load(os.path.join(path, "state.npz")), c["N"], c["frames"]
    steps, network, every = json.loads(str(d["steps"])), Network(0, c["width"], c["depth"], c["activation"]), N // frames
    thetas = np.full((N + 1, network.n_params), np.nan)
    thetas[:len(d["params"])] = d["params"]
    domain, (exact, midpoint) = reference(c, (3840, N))
    x, m, near = jnp.array(domain.x), domain.mass, np.hypot(*domain.x) < 0.1
    size = lambda u, w=m: float(np.sqrt(np.sum(u ** 2, axis=1) @ w))
    u = np.array([np.asarray(network.values(jnp.array(q), x)[0]) for q in thetas[every::every]])
    n = size(exact[0])

    # error caused by the wrong boundary values alone: the wave equation with the trace of p of the network as Dirichlet data
    trace = np.array([np.asarray(network.values(jnp.array(q), x[:, domain.B])[0][:, 0]) for q in thetas])
    integral = np.concatenate([[0 * trace[0]], np.cumsum((trace[1:] + trace[:-1]) / 2, axis=0)]) * c["T"] / N

    def on_boundary(values):
        out = np.zeros(len(m))
        out[domain.B] = values
        return out

    def data(table):
        return lambda _, t: on_boundary(table[int(round(t / c["T"] * N))])
    from_boundary = np.array([domain.fields(*y[1:]) for y in domain.solve(data(integral), data(trace), c["T"], N, every)])
    defects = lambda k: float(np.sqrt(np.mean([s[k] ** 2 for s in steps]))) / n
    usual = [s["seconds"] for s in steps if not s["compiled"]]
    failed = any(s["failed"] for s in steps)
    split = lambda e: {"p": [size(q[:, :1]) / n for q in e], "v": [size(q[:, 1:]) / n for q in e], "v_corner": [size(q[:, 1:], m * near) / n for q in e]}
    result = {"config": config, "n_params": network.n_params, "fit_error": float(d["fit_error"]), "runtime": float(sum(s["seconds"] for s in steps)),
              "seconds_per_step": float(np.median(usual)) if usual else None, "failed": failed, "failed_at": len(steps) * c["T"] / N if failed else None,
              "t": (np.arange(1, frames + 1) * c["T"] / frames).tolist(), "error": [size(a - b) / n for a, b in zip(u, exact)],
              "error_projection": [size(a - b) / n for a, b in zip(u, midpoint)], "error_time": [size(a - b) / n for a, b in zip(midpoint, exact)],
              "error_parts": split(u - midpoint), "from_boundary": [size(q) / n for q in from_boundary], "from_boundary_parts": split(from_boundary),
              "trace": [[v / n for v in domain.boundary_norms(on_boundary(trace[k]))] for k in range(every, N + 1, every)],
              "defect_interior": defects("interior"), "defect_boundary": defects("boundary"), "steps": {k: [s[k] for s in steps] for k in steps[0]},
              "starts": int(d["starts"]), "devices": [d.device_kind for d in jax.devices()], "backend": jax.default_backend(),
              "peak_memory": [(d.memory_stats() or {}).get("peak_bytes_in_use") for d in jax.devices()]}
    write(os.path.join(path, "fields.npz"), lambda part: np.savez(part, u=u.astype(np.float32), from_boundary=from_boundary.astype(np.float32), x=domain.x, mass=m, t=result["t"]))
    write_json(os.path.join(path, "result.json"), result)
    pc = lambda v: " ".join("%.2f" % (100 * v[int(round(frames * q / 6)) - 1]) for q in range(1, 7)) if frames % 6 == 0 else "%.2f" % (100 * v[-1])
    print(f"  RESULT total % {pc(result['error'])} | without time step {pc(result['error_projection'])} | p {pc(result['error_parts']['p'])} | v at the corner "
          f"{pc(result['error_parts']['v_corner'])} | from the boundary values {pc(result['from_boundary'])} | {result['runtime']:.0f} s"
          + (f" | FAILED at t = {result['failed_at']:.3f}" if failed else ""), flush=True)


def summarize():
    # all finished runs, also those of other jobs with the same folder; then the figure (needs matplotlib, an error does not stop the study)
    results = []
    root = os.path.join(options.out, "runs")
    for name in sorted(os.listdir(root)):
        if os.path.exists(os.path.join(root, name, "result.json")):
            results.append(open(os.path.join(root, name, "result.json")).read())
    file = os.path.join(options.out, "summary.jsonl")

    def save(part):
        with open(part, "w") as f:
            f.write("\n".join(results) + "\n")
    write(file, save)
    try:
        subprocess.run([sys.executable, os.path.join(HERE, "plot.py"), file], check=True, capture_output=True, text=True, timeout=300, env={**os.environ, "JAX_PLATFORMS": "cpu", "MPLBACKEND": "Agg"})
    except (subprocess.SubprocessError, OSError) as e:
        print("  no figure:", (getattr(e, "stderr", None) or str(e)).strip().splitlines()[-1:], flush=True)


def main():
    todo = configurations()
    for c in todo:
        assert c["N"] % c["frames"] == 0, "--frames has to divide all N"
    if options.list:
        for c in todo:
            path = folder(c)
            state = "finished" if os.path.exists(os.path.join(path, "result.json")) else "not started"
            if state != "finished" and os.path.exists(os.path.join(path, "state.npz")):
                state = f"step {int(np.load(os.path.join(path, 'state.npz'))['done'])}/{c['N']}"
            print(os.path.basename(path), state)
        return
    e = report(options.out)
    assert e["x64"] and e["dtype"] == "float64", "double precision is needed"
    if not e["gpu_used"] and not options.cpu:
        sys.exit("No GPU found by JAX, stopped (--cpu: run on the CPU). See environment_*.json")
    watch(options.out)
    failures = 0
    for i, c in enumerate(todo):
        path = folder(c)
        if os.path.exists(os.path.join(path, "result.json")) and not options.evaluate:
            continue
        print(f"[{i + 1}/{len(todo)}] {os.path.basename(path)}", flush=True)
        os.makedirs(path, exist_ok=True)
        try:
            write_json(os.path.join(path, "config.json"), c)
            if options.evaluate and not os.path.exists(os.path.join(path, "state.npz")):
                continue
            if integrate(c, path):
                evaluate(c, path)
                summarize()
        except Exception:  # the other runs go on
            failures += 1
            traceback.print_exc()
    print("study finished" + (f", {failures} runs stopped with an error" if failures else ""), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
