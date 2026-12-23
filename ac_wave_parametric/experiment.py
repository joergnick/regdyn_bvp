import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import jax
from jax import numpy as jnp
import numpy as np

from geometry import Strip, WaveSpeed, centers_along, horseshoe, square
from integrator import MidpointWave, fit_krylov
from network import Network
from reference import Reference
from sampling import Sampler, sobol

# One run = problem + network + integrator settings (a flat dict), evaluated against the spectral element reference at
# K parameters a (Sobol points of [-1, 1]^m that the integrator never sees). Results: one json line per run.
# usage: python experiment.py results_file '{"problem": "square_mode", "N": 100, ...}' ['{...}' ...]

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser(os.environ.get("REGDYN_CACHE", "~/.cache/regdyn_bvp/ac_wave"))
DEFAULTS = dict(problem="square_mode", m=0, a_max=0.2, chi_width=0.3, sigma=0.125, bump=1 / 3, T=2.0,  # problem
                width=10, depth=4, activation="tanh", residual=False, inject=False, seed=0, scale_x=1.0, scale_a=0.3,  # network
                fit_iterations=200, fit_tol=1e-5, grad_weight=0.1, fit_interior=None, krylov=2, fit_evolved=None,
                kind="qmc", n_interior=None, n_boundary=None, n_nodes=10, panel=0.5, n_a=5,  # quadrature
                N=100, eps=1e-3, gauss_steps=20, refresh=1, alpha=1, beta=1.0, lam=1, tol_gain=1e-2, resample=True,  # scheme
                defect_tol=None, max_evolved=None, memory=6, tol_power=2,  # number of evolved parameters, see MidpointWave
                frames=4, K=32, time_limit=3600)
FIT_KEYS = ["problem", "m", "width", "depth", "activation", "residual", "seed", "scale_x", "scale_a", "fit_iterations",
            "fit_tol", "grad_weight", "fit_interior", "krylov", "a_max", "chi_width", "sigma",
            "bump"]


def make_problem(name, m, a_max, chi_width, sigma, bump):
    # domain, wave speed, psi_0, p_0 (v_0 = -grad psi_0) as functions of x (2, M). For the horseshoe: sigma is the width
    # of the pulse, and for m = 1 the bump is at the fraction `bump` of the centre line (m > 1: equally spaced bumps)
    zero = lambda x: 0.0 * x[0]
    if name == "square_mode":  # two eigenfunctions of (-1, 1)^2
        domain, k = square(2.0), np.pi / 2
        p0 = lambda x: (jnp.sin(k * (x[0] + 1)) * jnp.sin(k * (x[1] + 1))
                        + 0.5 * jnp.sin(2 * k * (x[0] + 1)) * jnp.sin(k * (x[1] + 1)))
        centers = np.array([[0.4, 0.3], [-0.4, -0.3], [-0.4, 0.4], [0.4, -0.4]])[:m]
        return domain, WaveSpeed(None, centers, chi_width, a_max), zero, p0
    if name == "square_pulse":  # Gaussian pulse (below 1e-5 on Gamma), bumps chi_j on a ring around it
        domain = square(2.0)
        p0 = lambda x: jnp.exp(-((x[0] + 0.1) ** 2 + x[1] ** 2) / (2 * 0.2 ** 2))
        phi = 2 * np.pi * np.arange(m) / max(m, 1)
        centers = 0.5 * np.stack([np.cos(phi), np.sin(phi)], axis=1)
        return domain, WaveSpeed(None, centers, chi_width, a_max), zero, p0
    if name == "horseshoe":  # pulse of width sigma at the end of the first leg, bumps chi_j on the centre line
        domain = horseshoe(leg=1.0, radius=0.8, w=0.35)
        P, phi = domain.points[0], domain.angles[0]
        tangent, normal = np.array([np.cos(phi), np.sin(phi)]), np.array([-np.sin(phi), np.cos(phi)])

        def p0(x):
            # odd in s and, by mirror images, odd around r = +-w: p_0 and all its even normal derivatives vanish on Gamma
            s, r = tangent @ (x - P[:, None]), normal @ (x - P[:, None])
            gauss = lambda q: jnp.exp(-q ** 2 / (2 * sigma ** 2))
            across = gauss(r) - gauss(r - 2 * domain.w) - gauss(r + 2 * domain.w)
            return jnp.where(jnp.abs(r) <= domain.w * (1 + 1e-9), across, 0.0) * s / sigma * jnp.exp(0.5) * gauss(s)
        centers = centers_along(domain, m)
        if m == 1:
            centers = np.asarray(domain.map(jnp.array([bump * domain.length]), jnp.zeros(1))[0]).T
        return domain, WaveSpeed(None, centers, chi_width, a_max), zero, p0
    raise ValueError(name)


def initial_value(psi0, p0):
    def u0(x):
        g = jax.vmap(jax.grad(lambda y: psi0(y[:, None])[0]), in_axes=1)(x)
        return jnp.concatenate([p0(x)[:, None], -g], axis=1)
    return u0


def memory_guard(limit=6, interval=3):
    # ends this process if less than `limit` percent of the system memory is available
    def watch():
        while True:
            out = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
            free = [int(s.split(":")[1].strip(" %\n")) for s in out.splitlines() if "free percentage" in s]
            if free and free[0] < limit:
                print(f"memory guard: only {free[0]} % available, stopping", flush=True)
                os._exit(3)
            time.sleep(interval)
    threading.Thread(target=watch, daemon=True).start()


def test_parameters(m, K):
    if m == 0:
        return np.zeros((0, 1))
    return 2 * sobol(m, np.random.default_rng(12345)).random(K).T - 1


class Evaluation:
    # relative L2(Omega x A) error of the network against the reference at the test parameters
    # relative error of the reference for the horseshoe with sigma = 0.125: below 1e-5 for a_max = 0.2, 6e-4 for
    # a_max = 0.6 (a = -1); with size 0.35, degree 7, as before: 3e-3 to 6e-3, and 0.13
    def __init__(self, domain, speed, psi0, p0, times, K, size=0.2, degree=9):
        self.reference = Reference(domain, speed, psi0, p0, size, degree)
        self.a = test_parameters(speed.m, K)
        self.times = times
        self.u = self.reference.solve(self.a, times)  # (frames, K, N, 3)

    def network_values(self, network, params, a):
        x = jnp.array(self.reference.x)
        z = jnp.concatenate([x, jnp.repeat(jnp.array(a)[:, None], x.shape[1], axis=1)])
        return np.asarray(network.values(params, z)[0])

    def projection_errors(self, network, frames, steps, K=8):
        # the same error against the non-parametric implicit midpoint solution with the same time step, i.e. the part
        # of the error that is due to the parametrization (K of the test parameters)
        K = min(K, self.a.shape[1])
        u = self.reference.solve_midpoint(self.a[:, :K], self.times[-1], steps, len(self.times) - 1)
        return self.errors(network, frames, u)["error"]

    def errors(self, network, frames, reference=None):
        result = {"error": [], "error_p": [], "error_max": [], "norm": []}
        for params, u in zip(frames, self.u if reference is None else reference):
            if not np.all(np.isfinite(params)):
                for key in result:
                    result[key].append(float("nan"))
                continue
            un = np.stack([self.network_values(network, params, self.a[:, k]) for k in range(u.shape[0])])
            e, n = self.reference.norms(un - u), self.reference.norms(u)
            ep, np_ = (self.reference.norms(v[..., :1]) for v in (un - u, u))
            result["error"].append(float(np.sqrt(np.mean(e ** 2) / np.mean(n ** 2))))
            result["error_p"].append(float(np.sqrt(np.mean(ep ** 2) / np.mean(np_ ** 2))))
            result["error_max"].append(float(np.max(e / n)))
            result["norm"].append(float(np.sqrt(np.mean(n ** 2))))
        return result


def trace_norms(domain, m, network, frames):
    # L2(Gamma x A) norms of p and of its tangential derivative, on a fine quadrature independent of the integrator
    sampler = Sampler(domain, m, "gauss", n_nodes=12, panel=0.1) if m == 0 else Sampler(domain, m, "qmc", 1024, 16384, seed=7)
    z, w, t = sampler.boundary()
    result = []
    for params in frames:
        u, g = network.values(params, z)
        result.append([float(jnp.sqrt(jnp.sum(w * v ** 2))) for v in (u[:, 0], jnp.sum(g[:, :, 0] * t.T, axis=1))])
    return result


def setup(config):
    c = {**DEFAULTS, **config}
    domain, speed, psi0, p0 = make_problem(c["problem"], c["m"], c["a_max"], c["chi_width"], c["sigma"], c["bump"])
    network = Network(c["m"], c["width"], c["depth"], c["activation"], c["residual"], inject=c["inject"])
    # default: about 6 rows per parameter (3 per node in Omega, 2 per node on Gamma). Gamma needs as many nodes as
    # Omega for m > 0: with 1/4 of them, the H1(Gamma) part of the defect was overfitted to the nodes (m = 4, t = 3:
    # defect 0.12 on the nodes, 0.58 on independent points; with equal numbers 0.14 and 0.20)
    c["n_interior"] = c["n_interior"] or max(1024, int(1.15 * network.n_params))
    c["n_boundary"] = c["n_boundary"] or (c["n_interior"] if c["m"] > 0 else c["n_interior"] // 4)
    sampler = Sampler(domain, c["m"], c["kind"], c["n_interior"], c["n_boundary"], c["n_nodes"], c["panel"], c["n_a"])
    return c, domain, speed, psi0, p0, network, sampler


def fitted_parameters(c, domain, speed, psi0, p0, network):
    key = json.dumps({k: c[k] for k in FIT_KEYS + (["fit_evolved"] if c["fit_evolved"] else [])}, sort_keys=True)
    file = os.path.join(CACHE, f"fit_{c['problem']}_{network.tag}_{hashlib.md5(key.encode()).hexdigest()[:10]}.npz")
    if os.path.exists(file):
        data = np.load(file)
        return data["params"], float(data["error"])
    # the fit has up to 18 rows per node (values and gradients of p, v and of the auxiliary outputs)
    n = c["fit_interior"] or max(1024, 3 * min(c["fit_evolved"] or network.n_params, network.n_params) // 4)
    sampler = Sampler(domain, c["m"], "qmc", n, max(256, n // 4), c["n_nodes"], c["panel"], c["n_a"], seed=1)
    params, error = fit_krylov(network, initial_value(psi0, p0), speed, sampler, c["krylov"], c["seed"], c["scale_x"],
                               c["scale_a"], iterations=c["fit_iterations"], tol=c["fit_tol"],
                               grad_weight=c["grad_weight"], evolved=c["fit_evolved"])
    os.makedirs(CACHE, exist_ok=True)
    np.savez(file, params=params, error=error)
    return params, error


_evaluations = {}


def run(config, results=None, verbose=True):
    c, domain, speed, psi0, p0, network, sampler = setup(config)
    times = [c["T"] * i / c["frames"] for i in range(c["frames"] + 1)]
    params, fit_error = fitted_parameters(c, domain, speed, psi0, p0, network)
    key = (c["problem"], c["m"], c["a_max"], c["chi_width"], c["sigma"], c["bump"], c["T"], c["frames"], c["K"])
    if key not in _evaluations:
        _evaluations[key] = Evaluation(domain, speed, psi0, p0, times, c["K"])
    integrator = MidpointWave(network, params, speed, sampler, c["eps"], c["gauss_steps"], c["refresh"], c["alpha"],
                              c["lam"], tol_gain=c["tol_gain"], resample=c["resample"], beta=c["beta"],
                              defect_tol=c["defect_tol"], max_evolved=c["max_evolved"], memory=c["memory"],
                              tol_power=c["tol_power"])
    frames = integrator.integrate(c["N"], c["T"], c["frames"], verbose=verbose, time_limit=c["time_limit"])
    out = {"config": config, "n_params": network.n_params, "fit_error": fit_error, "runtime": integrator.runtime,
           "t": times, **_evaluations[key].errors(network, frames),
           "error_projection": _evaluations[key].projection_errors(network, frames, c["N"]),
           "trace": trace_norms(domain, c["m"], network, frames),
           "defect": float(np.max([h["defect"] for h in integrator.history])),
           "defect_mean": float(np.mean([h["defect"] for h in integrator.history])),
           "defect_interior": float(np.sqrt(np.mean([h.get("interior", np.nan) ** 2 for h in integrator.history]))),
           "defect_boundary": float(np.sqrt(np.mean([h.get("boundary", np.nan) ** 2 for h in integrator.history]))),
           "beta": [h.get("beta", np.nan) for h in integrator.history] if c["beta"] == "balance" else c["beta"],
           "rejected": int(sum(h.get("rejected", 0) for h in integrator.history)),
           "steps": {k: [float("%.4g" % h.get(k, np.nan)) for h in integrator.history]
                     for k in ("defect", "check", "evolved", "attempts", "seconds")},
           "gn_mean": float(np.mean([h["gn"] for h in integrator.history]))}
    tag = hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    out["frames_file"] = os.path.join(CACHE, f"frames_{tag}.npy")
    np.save(out["frames_file"], np.array(frames))
    print(f"{json.dumps(config)}\n  => n = {network.n_params}, fit {fit_error:.1e}, error "
          + " ".join(f"{e:.2e}" for e in out["error"]) + f" (projection {out['error_projection'][-1]:.2e}), defect max {out['defect']:.2e} mean {out['defect_mean']:.2e}, "
          f"GN {out['gn_mean']:.1f}, rejected {out['rejected']}, {out['runtime']:.0f} s", flush=True)
    if results:
        os.makedirs(os.path.dirname(os.path.abspath(results)), exist_ok=True)
        with open(results, "a") as f:
            f.write(json.dumps(out) + "\n")
    return out


def done(results, config):
    if not os.path.exists(results):
        return False
    return any(json.loads(line)["config"] == config for line in open(results))


if __name__ == "__main__":
    memory_guard()
    for text in sys.argv[2:]:
        config = json.loads(text)
        if not done(sys.argv[1], config):
            run(config, sys.argv[1])
