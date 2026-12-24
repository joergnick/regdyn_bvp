import hashlib
import json
import os
import sys
import traceback

from jax import numpy as jnp
import numpy as np

import corner_network
from corner_convergence import plot
from corner_plateau import take
from experiment import CACHE, HERE, done, memory_guard
from input_networks import fourier
from integrator import MidpointWave, fit_krylov
from geometry import WaveSpeed
from network import Network
from semilinear import DEFAULTS as PROBLEM, boundary_error, extrapolated, initial_pulse, nonlinearity, reference
from semilinear_networks import Flexible

# Pulse that runs into the 270 degree corner, semilinear equation c^-2 d_t p + div v = g(p), g(p) = -kappa p^3 / (p_s^2 + p^2),
# with the solver, network and nodes of corner_convergence_gn5 (Jacobian renewed after every update, at most 5 iterations and 20
# rejections per step). No parametrization fulfills p = 0 on Gamma by construction, only the boundary term does this.
# usage: python semilinear_corner.py convergence             the 20 runs of the convergence plot, coarse time steps first
#        python semilinear_corner.py jobs file.json out.jsonl    list of configurations (read again after every run)
#        python semilinear_corner.py traces a.jsonl b.jsonl ...  norms of p on Gamma of all finished runs in these files -> TRACES
# A run is claimed by a file, saved after every 1/24 of the steps and continued after an interruption.

RESULTS = os.path.join(HERE, "results", "semilinear_corner_gn5.jsonl")
TRACES = os.path.join(HERE, "results", "semilinear_traces.jsonl")
DEFAULTS = dict(kind="mlp", width=32, depth=4, net={}, seed=0, node_seed=0, alpha=0, N=240, eps=1e-4, T=1.2, frames=6, kappa=2.0, p_s=0.3,
                n_interior=None, n_boundary=None, nodes=2.0, gauss_steps=5, refresh=5, max_refresh=4, max_rejections=20, fit_iterations=70, scaled=False, order=1)


def build(c, omega, psi0, u0):
    # network and fitted initial parameters; kind: mlp (network.py), flexible (semilinear_networks.py, options `net`), pretrained or enriched
    # (semilinear_pretrained.py)
    if c["kind"] == "mlp":
        network = Network(0, c["width"], c["depth"], "sin")
    elif c["kind"] == "pretrained":
        from semilinear_pretrained import load
        network = load(**c["net"])
    elif c["kind"] == "enriched":
        from semilinear_pretrained import Enriched
        network = Enriched(c["width"], c["depth"], c["seed"], **c["net"])
    else:
        network = Flexible(c["width"], c["depth"], **c["net"])
    file = os.path.join(CACHE, "fit_semicorner_" + hashlib.md5(json.dumps([c[k] for k in ("kind", "width", "depth", "net", "seed", "fit_iterations")],
                                                                         sort_keys=True).encode()).hexdigest()[:10] + ".npz")
    if not os.path.exists(file):
        sampler = corner_network.SectorSampler(omega, 1.2, min(2000, max(1500, int(0.6 * network.n_params))), 800, seed=1)
        options = dict(iterations=c["fit_iterations"], verbose=False, time_limit=1800)
        params, error = (fit_krylov(network, u0, WaveSpeed(), sampler, 2, c["seed"], 4.0, **options) if c["kind"] == "mlp" else
                         network.fit(u0, WaveSpeed(), sampler, seed=c["seed"], psi0=psi0, **options))
        np.savez(file, params=params, error=error)
    d = np.load(file)
    if not d["error"] < 1e-2:
        raise RuntimeError(f"initial fit failed: {d['error']:.1e}")
    return network, d["params"], float(d["error"])


def run(config, results):
    c = {**DEFAULTS, **config}
    problem = {**PROBLEM, "m": 0, "compact": True, "sigma": 0.1, "fine": 1.0, **{k: c[k] for k in ("T", "frames", "N", "kappa", "p_s")}}
    omega, psi0, u0 = initial_pulse(problem)
    network, params, fit_error = build(c, omega, psi0, u0)
    n_i = c["n_interior"] or int(c["nodes"] * network.n_params)
    sampler = corner_network.SectorSampler(omega, 1.2, n_i, c["n_boundary"] or n_i // 2, seed=c["node_seed"], graded=True)
    mi = MidpointWave(network, params, WaveSpeed(), sampler, c["eps"], c["gauss_steps"], c["refresh"], c["alpha"],
                      max_rejections=c["max_rejections"], max_refresh=c["max_refresh"], nonlinearity=nonlinearity(problem), scaled=c["scaled"], order=c["order"])
    tag = hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    checkpoint, parts = os.path.join(CACHE, f"checkpoint_semicorner_{tag}.npz"), min(24, c["N"] // c["frames"] * c["frames"])
    part = c["N"] // parts if c["N"] % parts == 0 else c["N"] // c["frames"]
    frames, runtime = [np.asarray(params)], 0.0
    if os.path.exists(checkpoint):
        s = np.load(checkpoint, allow_pickle=True)
        frames, runtime, mi.history, mi.mu = list(s["frames"]), float(s["runtime"]), list(s["history"]), float(s["mu"])
        mi.params, sampler.rng = frames[-1], np.random.default_rng(1000 + len(frames))
        print(f"  continued after step {len(frames) - 1}", flush=True)
    while len(frames) <= c["N"] and np.all(np.isfinite(frames[-1])):
        frames += mi.integrate(part, part * c["T"] / c["N"], part, verbose=False)[1:]
        runtime, h = runtime + mi.runtime, mi.history[-part:]
        np.savez(checkpoint[:-4] + "_new.npz", frames=frames, runtime=runtime, history=np.array(mi.history, dtype=object), mu=mi.mu)
        os.replace(checkpoint[:-4] + "_new.npz", checkpoint)
        print(f"  step {len(frames) - 1}/{c['N']}, {runtime:.0f} s, defect on other nodes {h[-1].get('check', np.nan):.2e}, GN "
              f"{np.mean([q['gn'] for q in h]):.1f}, rejected {np.mean([q.get('rejected', 0) for q in h]):.1f}", flush=True)
    frames = np.array(frames + [np.full_like(frames[0], np.nan)] * (c["N"] + 1 - len(frames)))

    a = np.zeros((0, 1))
    ref, exact = extrapolated(problem, a)
    exact, midpoint = exact[0], reference(problem, c["N"], a)[1][0]
    every, x, mass = c["N"] // c["frames"], jnp.array(ref.domain.x), ref.domain.mass
    u = np.array([np.asarray(network.values(q, x)[0]) for q in frames[every::every]])
    now, near = ref.norm(exact), np.hypot(*ref.domain.x) < 0.1
    size = lambda w, m=mass: np.sqrt(np.sum(w.reshape(w.shape[0], w.shape[1], -1) ** 2, axis=-1) @ m)
    e = u - midpoint
    out = {"config": config, "n_params": network.n_params, "fit_error": fit_error, "runtime": runtime,
           "t": (np.arange(1, c["frames"] + 1) * c["T"] / c["frames"]).tolist(),
           "error": (size(u - exact) / now).tolist(), "error_projection": (size(e) / now).tolist(), "error_time": (size(midpoint - exact) / now).tolist(),
           "error_p": (size(e[..., :1]) / now).tolist(), "error_v": (size(e[..., 1:]) / now).tolist(),
           "error_v_corner": (size(e[..., 1:], mass * near) / now).tolist(),
           "from_boundary": (boundary_error(problem, network, frames, ref) / now).tolist(),
           "trace": [(np.array(ref.domain.boundary_norms(v[:, 0])) / k).tolist() for v, k in zip(u, now)],  # L2, H^{1/2}, H1
           "steps": {k: [float("%.4g" % h.get(k, np.nan)) for h in mi.history] for k in ("seconds", "gn", "rejected", "defect", "check", "interior", "boundary")}}
    out["frames_file"] = os.path.join(CACHE, f"frames_semicorner_{tag}.npy")
    np.save(out["frames_file"], frames[::max(1, c["N"] // 24)])
    import fcntl
    with open(results, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(out) + "\n")
    os.remove(checkpoint)
    pc = lambda k: " ".join("%.2f" % (100 * q) for q in out[k])
    print(f"RESULT {json.dumps(config)}\n  {network.n_params} parameters, fit {fit_error:.1e}, {runtime:.0f} s, GN {np.nanmean(out['steps']['gn']):.1f}, rejected "
          f"{np.nanmean(out['steps']['rejected']):.1f} | error {pc('error')} | network part {pc('error_projection')} | boundary values alone "
          f"{pc('from_boundary')} | v at the corner {pc('error_v_corner')}", flush=True)


def traces(files):
    # p - p(0) on Gamma at the 25 stored times and its time integral (the Dirichlet values of the potential psi): L2(Gamma) norm, H^{1/2}(Gamma)
    # and H1(Gamma) seminorms, relative to the norm of the solution at T, together with the error that these boundary values cause at T
    omega, psi0, u0 = initial_pulse({**PROBLEM, "m": 0, "compact": True, "sigma": 0.1})
    ref, exact = extrapolated({**PROBLEM, "m": 0, "compact": True, "sigma": 0.1, "fine": 1.0}, np.zeros((0, 1)))
    d, size = ref.domain, ref.norm(exact[0])[-1]
    x, known = jnp.array(d.x[:, d.B]), [json.loads(l)["config"] for l in open(TRACES)] if os.path.exists(TRACES) else []
    for r in [json.loads(l) for f in files for l in open(f)]:
        if r["config"] in known or not np.all(np.isfinite(r["error"])):
            continue
        network, frames = build({**DEFAULTS, **r["config"]}, omega, psi0, u0)[0], np.load(r["frames_file"])
        p = np.array([np.asarray(network.values(q, x)[0][:, 0]) for q in frames])
        p, dt = p - p[0], r["t"][-1] / (len(frames) - 1)
        G = np.concatenate([[0 * p[0]], np.cumsum((p[1:] + p[:-1]) / 2, axis=0) * dt])

        def norms(g):
            full = np.zeros(len(d.mass))
            full[d.B] = g
            return (np.array(d.boundary_norms(full)) / size).tolist()
        out = {"config": r["config"], "n_params": r["n_params"], "from_boundary": r["from_boundary"][-1], "error_v_corner": r["error_v_corner"][-1],
               "p": [norms(g) for g in p], "integral": [norms(g) for g in G]}
        with open(TRACES, "a") as f:
            f.write(json.dumps(out) + "\n")


def convergence():
    big = dict(kind="mlp", width=32, n_interior=7000, n_boundary=3500)
    return [dict(big, alpha=a, N=N, eps=e) for N in (30, 60, 120, 240, 480) for e in (1e-4, 1e-5) for a in (0, 1)]


if __name__ == "__main__":
    memory_guard()
    if sys.argv[1] == "traces":
        traces(sys.argv[2:])
        sys.exit()
    study = sys.argv[1] == "convergence"
    results = RESULTS if study else sys.argv[3]
    tried = set()
    while True:
        for c in convergence() if study else json.load(open(sys.argv[2])):
            text = json.dumps(c, sort_keys=True)
            claim = os.path.join(CACHE, "claim_semicorner_" + hashlib.md5(text.encode()).hexdigest()[:10])
            if text in tried or done(results, c) or not take(claim):
                continue
            tried.add(text)
            print(text, flush=True)
            try:
                run(c, results)
                if study:
                    plot("semilinear_gn5", results, "semilinear_corner_gn5")
            except Exception:
                traceback.print_exc()
            finally:
                os.remove(claim)
            break
        else:
            break
    print("finished", flush=True)
