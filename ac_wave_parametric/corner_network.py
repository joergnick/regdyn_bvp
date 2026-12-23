import fcntl
import hashlib
import json
import os
import sys

import jax
from jax import numpy as jnp
import numpy as np

from corner import Sector, radial_mesh
from experiment import CACHE, done, memory_guard
from geometry import WaveSpeed
from integrator import MidpointWave, fit_krylov
from input_networks import fourier, moving_fourier, siren, with_eigenfunctions
from network import Network
from sampling import sobol

# The regularized parametric midpoint rule (m = 0, c = 1) on a sector of angle omega with a pulse that runs into the
# corner, with the L2(Gamma) or the H1(Gamma) norm in the boundary term.
# usage: python corner_network.py results.jsonl '{"omega": 270, "alpha": 0, "seed": 0}' ...

DEFAULTS = dict(omega=270, R=1.2, sigma=0.1, distance=0.6, T=1.2, N=240, frames=6, width=16, depth=4, seed=0, scale_x=4.0,
                alpha=0, beta=1.0, eps=1e-4, n_interior=4096, n_boundary=2048, fit_iterations=100,
                graded=False, node_seed=0, gauss_steps=20, refresh=1, max_rejections=20, max_refresh=4, mixed=False, pool=1, residual=False,
                kind="mlp", activation="sin", features=12, sigma_b=1.0, period=None, frame=None, omega0=30.0, search=False, extra=None, across=None)  # kind: mlp, fourier or siren (input_networks.py); frame: None, "common" or "own"


class SectorSampler:
    # randomly shifted Sobol points, as Sampler with kind "qmc". graded: half of the nodes are uniform, the other half is
    # concentrated at the corner, r = R u^2 with u uniform on (0, 1) (in Omega and on the two walls); all weights are
    # 1 / (n density of the mixture). pool > 1: importance sampling, n_interior and n_boundary nodes are selected from
    # `pool` times as many by the leverage scores of the tangent space (kind "leverage", MidpointWave.sample)

    def __init__(self, omega, R, n_interior, n_boundary, seed=0, graded=False, pool=1, m=0):
        # m > 0: the nodes get m further coordinates a in [-1, 1]^m (Omega x A, Gamma x A)
        self.d_a = m
        self.kind = "leverage" if pool > 1 else "qmc"
        self.omega, self.R, self.graded = omega, R, graded
        self.n_keep, self.rng = (n_interior, n_boundary), np.random.default_rng(seed)
        n_interior, n_boundary = int(pool * n_interior), int(pool * n_boundary)
        self.n_pool = (n_interior, n_boundary)
        points = lambda d, n: sobol(d, self.rng).random(2 ** int(np.ceil(np.log2(n))))[:n].T
        parts = (lambda n: (n - n // 2, n // 2)) if graded else (lambda n: (n,))
        self.u, self.b = [points(2 + m, n) for n in parts(n_interior)], [points(1 + m, n) for n in parts(n_boundary)]

    def resized(self, factor, seed=0):
        return SectorSampler(self.omega, self.R, *[int(np.ceil(factor * n)) for n in self.n_keep], seed=seed,
                             graded=self.graded)

    def interior(self):
        R, omega, area = self.R, self.omega, self.omega * self.R ** 2 / 2
        u = [(q + self.rng.random((2 + self.d_a, 1))) % 1.0 for q in self.u]
        r = np.concatenate([R * np.sqrt(u[0][0])] + [R * q[0] ** 2 for q in u[1:]])
        phi, n = omega * np.concatenate([q[1] for q in u]), self.n_pool[0]
        density = np.full(n, 1 / area)
        if self.graded:
            r = np.maximum(r, 1e-12)
            density = 0.5 * density + 0.5 / (2 * np.sqrt(R * r) * omega * r)
        a = 2 * np.concatenate([q[2:] for q in u], axis=1) - 1
        return jnp.array(np.concatenate([[r * np.cos(phi), r * np.sin(phi)], a])), jnp.array(1 / (n * density))

    def boundary(self):
        R, omega, length, n = self.R, self.omega, self.R * (2 + self.omega), self.n_pool[1]
        shifted = [(q + self.rng.random((1 + self.d_a, 1))) % 1.0 for q in self.b]
        u, a = [q[0] for q in shifted], 2 * np.concatenate([q[1:] for q in shifted], axis=1) - 1
        s = np.concatenate([length * u[0]] + [R * ((2 * q) % 1.0) ** 2 + R * (q >= 0.5) for q in u[1:]])
        phi = np.where(s < R, 0.0, np.where(s < 2 * R, omega, (s - 2 * R) / R))
        r = np.where(s < R, s, np.where(s < 2 * R, s - R, R))
        c, d, arc = np.cos(phi), np.sin(phi), s >= 2 * R
        density = np.full(n, 1 / length)
        if self.graded:
            density = 0.5 * density + np.where(arc, 0.0, 0.5 / (4 * np.sqrt(R * np.maximum(r, 1e-12))))
        return (jnp.array(np.concatenate([[r * c, r * d], a])), jnp.array(1 / (n * density)),
                jnp.array([np.where(arc, -d, c), np.where(arc, c, d)]))


def problem(c):
    # psi_0 and u_0 = (p_0, v_0) as functions of x (2, M)
    omega, sigma = np.radians(c["omega"]), c["sigma"]
    d = -np.array([np.cos(omega / 2), np.sin(omega / 2)])  # direction of the pulse: along the bisector into the corner
    center = -c["distance"] * d
    # across: width of the pulse perpendicular to its direction (None: sigma, a round pulse, which spreads out in all directions)
    e, wide = np.array([-d[1], d[0]]), c.get("across") or sigma
    M = np.outer(d, d) / sigma ** 2 + np.outer(e, e) / wide ** 2
    psi0 = lambda x: jnp.exp(-jnp.sum((x - center[:, None]) * (M @ (x - center[:, None])), axis=0) / 2) * sigma

    def u0(z):  # one-way pulse psi_0(x - d t): p = -d grad psi_0, v = -grad psi_0
        g = -(M @ (z - center[:, None])) * psi0(z)
        return jnp.stack([-(d @ g), -g[0], -g[1]], axis=1)
    return omega, psi0, u0


def reference(c, steps):
    # domain, and (p, v) at the nodes at the times T i / frames, i = 1, ..., frames
    omega, psi0, u0 = problem(c)
    domain = Sector(omega, radial_mesh(c["R"], 0.004, 0.15), int(np.ceil(omega * c["R"] / 0.15)))
    x, zero = jnp.array(domain.x), lambda x, t: np.zeros(x.shape[1])
    start = [np.array(psi0(x)), np.array(u0(x)[:, 0])]
    for q in start:
        q[domain.B] = 0.0
    out = []
    for n in steps:
        key = str([c[k] for k in ("omega", "R", "sigma", "distance", "T", "frames")] + [n, len(domain.mass)] + ([c["across"]] if c.get("across") else []))
        file = os.path.join(CACHE, f"reference_corner_{hashlib.md5(key.encode()).hexdigest()[:10]}.npy")
        if not os.path.exists(file):
            os.makedirs(CACHE, exist_ok=True)
            part = file[:-4] + f"_{os.getpid()}.npy"  # renamed at the end, so that no other process reads half a file
            np.save(part, [domain.fields(*y[1:]) for y in domain.solve(zero, zero, c["T"], n, n // c["frames"], *start)])
            os.replace(part, file)
        out.append(np.load(file))
    return domain, out


def run(config):
    c = {**DEFAULTS, **config}
    omega, psi0, u0 = problem(c)
    network, speed = {"mlp": lambda: Network, "fourier": lambda: fourier(c["features"], c["sigma_b"], c["seed"], c["period"]),
                      "siren": lambda: siren(c["omega0"])}[c["kind"]]()(0, c["width"], c["depth"], c["activation"], c["residual"]), WaveSpeed()
    sampler = SectorSampler(omega, c["R"], c["n_interior"], c["n_boundary"], seed=c["node_seed"], graded=c["graded"], pool=c["pool"])
    key = str([c[k] for k in ("omega", "R", "sigma", "distance", "width", "depth", "seed", "scale_x", "fit_iterations")] + ["residual"] * c["residual"]
              + ([c[k] for k in ("kind", "activation", "features", "sigma_b", "omega0")] if c["kind"] != "mlp" or c["activation"] != "sin" else [])
              + ([c["period"]] if c["period"] else []) + (["across", c["across"]] if c["across"] else []))
    file = os.path.join(CACHE, f"fit_corner_{hashlib.md5(key.encode()).hexdigest()[:10]}.npz")
    if not os.path.exists(file):
        fitted = fit_krylov(network, u0, speed, SectorSampler(omega, c["R"], max(1500, network.n_params), 800, seed=1), 2,
                                c["seed"], c["scale_x"], iterations=c["fit_iterations"], verbose=False, time_limit=7200)
        if fitted[1] > 1e-3:  # a failed fit is not stored, and nothing is integrated from it
            raise RuntimeError(f"initial fit failed: relative error {fitted[1]:.2e}")
        np.savez(file, params=fitted[0], error=fitted[1])
    data_fit = np.load(file)
    params, fit_error = data_fit["params"], float(data_fit["error"])
    if c["frame"]:  # same initial values, shifts 0
        network = moving_fourier(c["features"], c["sigma_b"], c["seed"], c["frame"] == "common", c["period"])(0, c["width"], c["depth"], c["activation"], c["residual"])
        params = np.concatenate([params, np.zeros(network.n_params - len(params))])
    if c["extra"]:  # [size, K]: K eigenfunctions of the square (-size, size)^2 as additional neurons, same initial values, their weights are 0
        network = with_eigenfunctions(network, *c["extra"])
        params = np.concatenate([params, np.zeros(network.n_params - len(params))])
    mi = MidpointWave(network, params, speed, sampler, c["eps"], c["gauss_steps"], c["refresh"], c["alpha"], 1.0,
                      beta=c["beta"], max_rejections=c["max_rejections"], max_refresh=c["max_refresh"], mixed=c["mixed"], search=c["search"])
    # in c["frames"] parts; the parameters after every step and the history are saved after each part, so that an
    # interrupted run can be continued (with other shifts of the nodes)
    tag, part = hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10], c["N"] // c["frames"]
    checkpoint = os.path.join(CACHE, f"checkpoint_corner_{tag}.npz")
    frames, runtime = [np.asarray(params)], 0.0
    if os.path.exists(checkpoint):
        saved = np.load(checkpoint, allow_pickle=True)
        frames, runtime, mi.history, mi.mu = list(saved["frames"]), float(saved["runtime"]), list(saved["history"]), float(saved["mu"])
        mi.params, sampler.rng = frames[-1], np.random.default_rng(1000 + len(frames))
        print(f"  continued after step {len(frames) - 1}/{c['N']}", flush=True)
    while len(frames) <= c["N"] and np.all(np.isfinite(frames[-1])):
        frames += mi.integrate(part, part * c["T"] / c["N"], part, verbose=False)[1:]
        runtime, h = runtime + mi.runtime, mi.history[-part:]
        np.savez(checkpoint, frames=frames, runtime=runtime, history=np.array(mi.history, dtype=object), mu=mi.mu)
        print(f"  step {len(frames) - 1}/{c['N']}, {runtime:.0f} s, defect on other nodes {h[-1].get('check', np.nan):.2e}, "
              f"GN {np.mean([q['gn'] for q in h]):.1f}, rejected {np.mean([q.get('rejected', 0) for q in h]):.1f}", flush=True)
    frames += [np.full_like(frames[-1], np.nan)] * (c["N"] + 1 - len(frames))
    frames, mi.runtime = np.array(frames), runtime

    # reference with 3840 steps for all runs; the midpoint rule without network, with the time step of the run
    domain, (exact, midpoint) = reference(c, (3840, c["N"]))
    x, every = jnp.array(domain.x), c["N"] // c["frames"]
    size = lambda u: float(np.sqrt(np.sum(u ** 2, axis=1) @ domain.mass))
    values = [np.asarray(network.values(q, x)[0]) for q in frames[every::every]]
    # error caused by the wrong boundary values alone: the wave equation with the trace of the network as Dirichlet data
    trace = np.array([np.asarray(network.values(q, x[:, domain.B])[0][:, 0]) for q in frames])
    integral = np.concatenate([[0 * trace[0]], np.cumsum((trace[1:] + trace[:-1]) / 2, axis=0)]) * c["T"] / c["N"]

    def data(table):
        def f(_, t):
            out = np.zeros(len(domain.mass))
            out[domain.B] = table[int(round(t / c["T"] * c["N"]))]
            return out
        return f
    from_boundary = [size(domain.fields(*y[1:])) for y in domain.solve(data(integral), data(trace), c["T"], c["N"], every)]
    norms = [domain.boundary_norms(data(trace)(None, t)).tolist() for t in np.arange(1, c["frames"] + 1) * c["T"] / c["frames"]]
    n = size(exact[0])
    out = {"config": config, "n_params": network.n_params, "fit_error": float(fit_error), "runtime": mi.runtime,
           "t": (np.arange(1, c["frames"] + 1) * c["T"] / c["frames"]).tolist(),
           "error": [size(u - e) / n for u, e in zip(values, exact)],
           "error_projection": [size(u - e) / n for u, e in zip(values, midpoint)],
           "error_time": [size(u - e) / n for u, e in zip(midpoint, exact)],
           "steps": {k: [float("%.4g" % h.get(k, np.nan)) for h in mi.history] for k in ("seconds", "gn", "rejected", "defect", "check", "refreshes")},
           "from_boundary": [q / n for q in from_boundary], "trace": [[v / n for v in q] for q in norms],
           "defect_interior": float(np.sqrt(np.nanmean([h.get("interior", np.nan) ** 2 for h in mi.history]))) / n,
           "defect_boundary": float(np.sqrt(np.nanmean([h.get("boundary", np.nan) ** 2 for h in mi.history]))) / n}
    out["frames_file"] = os.path.join(CACHE, f"frames_corner_{tag}.npy")
    np.save(out["frames_file"], frames[::every])
    os.remove(checkpoint)
    return out


def run_and_store(config, results):
    out, text = run(config), json.dumps(config)
    with open(results, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # several processes may write to the same file
        f.write(json.dumps(out) + "\n")
    pc = lambda v: " ".join("%.2f" % (100 * q) for q in v)
    print(text, "fit %.1e, %.0f s | error %s | network part %s | from the boundary values %s | trace at T: L2 %.2e, H1/2 %.2e, H1 %.2e | defect interior %.2e boundary %.2e"
              % (out["fit_error"], out["runtime"], pc(out["error"]), pc(out["error_projection"]), pc(out["from_boundary"]),
                 *out["trace"][-1], out["defect_interior"], out["defect_boundary"]), flush=True)
    return out


if __name__ == "__main__":
    memory_guard()
    for text in sys.argv[2:]:
        if not done(sys.argv[1], json.loads(text)):
            run_and_store(json.loads(text), sys.argv[1])
