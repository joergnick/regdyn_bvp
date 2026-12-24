import fcntl
import hashlib
import json
import os
import sys
import time

import jax
from jax import numpy as jnp
import numpy as np
from scipy.stats import qmc
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from corner import Sector, radial_mesh
from corner_network import SectorSampler, problem
from experiment import CACHE, done, memory_guard, test_parameters
from geometry import WaveSpeed
from integrator import MidpointWave, fit_krylov
from network import Network

# Semilinear acoustic wave equation with many parameters on a sector with a reentrant corner,
#     c^-2 d_t p + div v = g(p),   d_t v + grad p = 0   in Omega,   p = 0 on Gamma,
#     c(x; a) = 1 + a_max sum_j a_j chi_j(x),  a in [-1, 1]^m,   g(p) = -kappa p^3 / (p_s^2 + p^2),
# one network for all a at once, L2(Gamma) (alpha = 0) or H1(Gamma) (alpha = 1) in the boundary term. The bumps chi_j are
# "defects" of the material on the way of the pulse to the corner and behind it. g is an absorption that acts on large
# pressures only, smooth, globally Lipschitz (constant 9/8 kappa) and monotone, so the setting of the paper applies.
# usage: python semilinear.py results_file '{"m": 8, "alpha": 1, ...}' ['{...}' ...]

DEFAULTS = dict(omega=270, R=1.2, sigma=0.1, distance=0.6, compact=False, T=1.2, frames=6,  # problem
                m=8, a_max=0.03, chi_width=0.12, kappa=2.0, p_s=0.3,
                width=32, depth=4, inject=False, modulated=False, corner_terms=0, seed=0, scale_x=4.0, scale_a=0.3, fit_iterations=100,  # network
                n_interior=7000, n_boundary=3500, graded=True, pool=1, node_seed=0, aligned=0.0,  # quadrature
                N=240, eps=1e-4, alpha=1, beta=1.0, gauss_steps=10, refresh=2, max_refresh=2, max_rejections=20,  # scheme
                mixed=False, split=0, persist=False, K=16, vertices=0)
FIT = ("omega", "R", "sigma", "distance", "m", "a_max", "chi_width", "width", "depth", "seed", "scale_x", "scale_a",
       "fit_iterations")


def initial_pulse(c):
    # omega, psi_0, u_0 = (p_0, v_0) as corner_network.problem. compact: psi_0 is multiplied by (1 - (q / distance)^8)^2,
    # q = distance to the centre, so that psi_0, p_0 and v_0 vanish on Gamma (wide pulses are otherwise not compatible
    # with p = 0 at the corner)
    omega, psi, u = problem(c)
    if not c["compact"]:
        return omega, psi, u
    d = -np.array([np.cos(omega / 2), np.sin(omega / 2)])
    center = -c["distance"] * d

    def psi0(x):
        q2 = jnp.minimum(jnp.sum((x - center[:, None]) ** 2, axis=0) / c["distance"] ** 2, 1.0)
        return psi(x) * (1 - q2 ** 4) ** 2

    def u0(z):
        g = jax.vmap(jax.grad(lambda y: psi0(y[:, None])[0]), in_axes=1, out_axes=1)(z)
        return jnp.stack([-(d @ g), -g[0], -g[1]], axis=1)
    return omega, psi0, u0


def bump_centers(c):
    # the m points of a hexagonal grid with spacing 0.22 closest to the pulse: distance to the segment from the initial
    # pulse to the corner, extended by the region around the corner; at least 0.1 away from Gamma
    omega, h = np.radians(c["omega"]), 0.22
    d = np.array([np.cos(omega / 2), np.sin(omega / 2)])
    n = np.array([-d[1], d[0]])
    i, j = np.meshgrid(np.arange(-12, 13), np.arange(-12, 13))
    s, t = 0.18 + h * (i * np.sqrt(3) / 2).ravel(), h * (j + 0.5 * (i % 2)).ravel()
    x = s[:, None] * d + t[:, None] * n
    r, phi = np.hypot(*x.T), np.arctan2(x[:, 1], x[:, 0]) % (2 * np.pi)
    wall = np.where(phi < omega, np.minimum(r * np.sin(np.minimum(phi, np.pi / 2)),
                                            r * np.sin(np.minimum(omega - phi, np.pi / 2))), -1.0)
    ok = (phi < omega) & (wall > 0.1) & (r < c["R"] - 0.2)
    x, s, t = x[ok], s[ok], t[ok]
    distance = np.hypot(s - np.clip(s, 0.0, c["distance"]), t)
    return x[np.lexsort((np.round(t, 6), np.round(distance, 6)))[:c["m"]]]


def nonlinearity(c):
    kappa, s2 = c["kappa"], c["p_s"] ** 2
    return None if kappa == 0 else (lambda p: -kappa * p ** 3 / (s2 + p ** 2))


class CornerNetwork(Network):
    # network + sum_b (C_b0 + sum_j a_j C_bj) B_b(x), with the singular functions of the corner as further basis functions
    # of the output layer: psi_k = chi(r) r^{k pi / omega} sin(k pi phi / omega), B = (psi_k, 0) and (0, grad psi_k).
    # In a reentrant corner grad p and v behave like r^{pi / omega - 1}, which a smooth network cannot represent. psi_k
    # vanishes on Gamma, so the boundary term does not see these functions. The coefficients C are the last parameters
    def __init__(self, omega, terms, *args, **options):
        super().__init__(*args, **options)
        self.omega, self.terms = omega, terms
        self.n_smooth, self.shape_c = self.n_params, (2 * terms, 1 + self.m)
        self.n_params += int(np.prod(self.shape_c))
        self.tag += f"_corner{terms}"

    def basis(self, x):
        # values (M, 2 terms, 3) and derivatives (M, 2, 2 terms, 3)
        half, tiny = self.omega / 2, 1e-7
        c, s = np.cos(half), np.sin(half)

        def psi(y):
            along, across = c * y[0] + s * y[1], c * y[1] - s * y[0]
            r2 = along ** 2 + across ** 2  # the cut of arctan2 is opposite to the bisector, outside of Omega
            k = jnp.arange(1, self.terms + 1) * np.pi / self.omega
            return jnp.exp(-(r2 / 0.16) ** 2) * r2 ** (k / 2) * jnp.sin(k * (jnp.arctan2(across, along) + half))

        def fields(y):
            g, zero = jax.jacfwd(psi)(y), jnp.zeros((self.terms, 1))
            return jnp.concatenate([jnp.concatenate([psi(y)[:, None], zero, zero], axis=1),
                                    jnp.concatenate([zero, g], axis=1)])
        # nodes closer than `tiny` to the corner are moved to this distance, in the same direction (stay on Gamma)
        r = jnp.hypot(x[0], x[1])
        direction = jnp.where(r > 0, x / jnp.where(r > 0, r, 1.0), jnp.array([[c], [s]]))
        x = jnp.where(r > tiny, x, tiny * direction)
        return jax.vmap(fields, in_axes=1)(x), jnp.moveaxis(jax.vmap(jax.jacfwd(fields), in_axes=1)(x), -1, 1)

    def _factors(self, z):
        return jnp.concatenate([jnp.ones((1, z.shape[1])), z[2:]]).T  # (1, a) (M, 1 + m)

    def _values(self, params, z):
        u, g = super()._values(params[:self.n_smooth], z)
        B, dB = self.basis(z[:2])
        C = self._factors(z) @ params[self.n_smooth:].reshape(self.shape_c).T  # (M, 2 terms)
        return u + jnp.einsum("mb,mbo->mo", C, B), g + jnp.einsum("mb,mdbo->mdo", C, dB)

    def _rows(self, params, z, alpha, beta):
        B, dB = self.basis(z[:2])
        rows = jnp.einsum("mo,mbo->mb", alpha, B) + jnp.einsum("mdo,mdbo->mb", beta, dB)
        rows = (rows[:, :, None] * self._factors(z)[:, None]).reshape(z.shape[1], -1)
        return jnp.concatenate([super()._rows(params[:self.n_smooth], z, alpha, beta), rows], axis=1)


class ParametricSampler(SectorSampler):
    # nodes in Omega x A and Gamma x A: the coordinates a of every node are further coordinates of the Sobol points
    # aligned: this fraction of the nodes has a = 0.7 t (1, ..., 1) + 0.3 a' with t = a_1 and a' uniform instead of a
    # uniform a, i.e. the measure on A is a mixture. For large m uniform points are never close to a = +-(1, ..., 1),
    # where the bumps add up and the error is largest
    def __init__(self, m, *args, aligned=0.0, **options):
        self.m, self.args, self.options = m, args, {**options, "aligned": aligned}
        super().__init__(*args, **options, m=m)
        rng = np.random.default_rng(options.get("seed", 0) + 1000)
        self.masks = [rng.random(n) < aligned if m and aligned else None for n in self.n_pool]

    def _align(self, z, mask):
        return z if mask is None else z.at[2:].set(jnp.where(mask, 0.7 * z[2] + 0.3 * z[2:], z[2:]))

    def interior(self):
        z, w = super().interior()
        return self._align(z, self.masks[0]), w

    def boundary(self):
        z, w, t = super().boundary()
        return self._align(z, self.masks[1]), w, t

    def resized(self, factor, seed=0):
        omega, R, *n = self.args
        return ParametricSampler(self.m, omega, R, *[int(np.ceil(factor * k)) for k in n],
                                 **{**self.options, "seed": seed, "pool": 1})


class SemilinearReference:
    # spectral elements in polar coordinates (corner.Sector), implicit midpoint rule for
    #     c^-2 d_tt psi = Laplace psi + g(d_t psi),  p = d_t psi, v = -grad psi,  psi = 0 on Gamma;
    # the nonlinear equation for the midpoint value is solved by fixed-point iteration (contraction factor of order tau)
    def __init__(self, c, fine=0.6):  # fine = 0.6 and 1 differ by 2e-5 in the norms;
        # error (against free_space.py, sigma = 0.1, t = 0.2, relative): 2.0e-3 (0.6), 0.9e-3 (1)
        self.omega, self.psi0, self.u0 = initial_pulse(c)
        self.domain = Sector(self.omega, radial_mesh(c["R"], 0.004, 0.15 / fine), int(np.ceil(fine * self.omega * c["R"] / 0.15)))
        self.speed, self.g, self.c = WaveSpeed(None, bump_centers(c), c["chi_width"], c["a_max"]), nonlinearity(c), c

    def solve(self, a, steps):
        # a (m,): (frames, nodes, 3)
        d, x = self.domain, jnp.array(self.domain.x)
        speed = np.asarray(self.speed(x, jnp.repeat(jnp.array(a)[:, None], x.shape[1], axis=1)))
        I, tau, every = d.I, self.c["T"] / steps, steps // self.c["frames"]
        M, W = (d.mass / speed ** 2)[I], d.mass[I]
        lu = splu((sp.diags(M) + tau ** 2 / 4 * d.K_II).tocsc())
        psi, p = np.array(self.psi0(x)), np.array(self.u0(x)[:, 0])
        psi[d.B] = p[d.B] = 0.0
        out, q, dq = [], p[I], 0.0
        g = self.g and (lambda v: -self.c["kappa"] * v ** 3 / (self.c["p_s"] ** 2 + v ** 2))
        for n in range(1, steps + 1):
            rhs = M * p[I] - tau / 2 * (d.K_II @ psi[I])
            if g is None:
                q = lu.solve(rhs)
            else:
                q = p[I] + dq / 2  # extrapolated midpoint value
                for _ in range(20):
                    new = lu.solve(rhs + tau / 2 * W * g(q))
                    change, q = np.abs(new - q).max(), new
                    if change < 1e-7:
                        break
                else:
                    raise RuntimeError("fixed-point iteration did not converge")
            dq = 2 * (q - p[I])
            psi[I] += tau * q
            p[I] = 2 * q - p[I]
            if n % every == 0:
                out.append(d.fields(psi, p))
        return np.array(out)

    def norm(self, u):
        return np.sqrt(np.sum(u ** 2, axis=-1) @ self.domain.mass)


def reference(c, steps, parameters):
    # solutions (K, frames, nodes, 3) for the given parameters (m, K), cached
    ref = SemilinearReference(c, c.get("fine", 0.6))  # the key contains the number of nodes
    key = json.dumps([c[k] for k in ("omega", "R", "sigma", "distance", "T", "frames", "m", "a_max", "chi_width", "kappa", "p_s")]
                     + [steps, len(ref.domain.mass), np.round(parameters, 10).tolist()] + (["compact"] if c["compact"] else []))
    file = os.path.join(CACHE, f"reference_semilinear_{hashlib.md5(key.encode()).hexdigest()[:10]}.npy")
    if not os.path.exists(file):
        os.makedirs(CACHE, exist_ok=True)
        values = np.array([ref.solve(a, steps) for a in parameters.T], dtype=np.float32)
        np.save(file[:-4] + f"_{os.getpid()}.npy", values)
        os.replace(file[:-4] + f"_{os.getpid()}.npy", file)
    return ref, np.load(file)


def extrapolated(c, a):
    # Richardson extrapolation of the midpoint rule (second order, even error expansion) with 480 and 960 steps
    ref, coarse = reference(c, 480, a)
    return ref, (4 * reference(c, 960, a)[1] - coarse) / 3


def evaluation_parameters(c):
    # a = 0, K Sobol points and `vertices` random corners of the parameter domain [-1, 1]^m, then the two corners
    # a = (1, ..., 1), (-1, ..., -1)
    m = c["m"]
    return np.concatenate([np.zeros((m, 1)), test_parameters(m, c["K"]) if m else np.zeros((0, 0)),
                           np.random.default_rng(77).choice([-1.0, 1.0], (m, c["vertices"])),
                           np.ones((m, 1)), -np.ones((m, 1))], axis=1) if m else np.zeros((0, 1))


def setup(config):
    c = {**DEFAULTS, **config}
    omega, _, u0 = initial_pulse(c)
    speed = WaveSpeed(None, bump_centers(c), c["chi_width"], c["a_max"])
    args, options = (c["m"], c["width"], c["depth"], "sin"), dict(inject=c["inject"], modulated=c["modulated"])
    network = CornerNetwork(omega, c["corner_terms"], *args, **options) if c["corner_terms"] else Network(*args, **options)
    return c, omega, u0, speed, network


def fitted(c, omega, u0, speed, network):
    # the singular functions start with the coefficients 0: the initial pulse has not reached the corner
    if c["corner_terms"]:
        smooth = Network(network.m, network.width, network.depth, "sin", inject=network.inject, modulated=network.modulated)
        params, error = fitted({**c, "corner_terms": 0}, omega, u0, speed, smooth)
        return np.concatenate([params, np.zeros(network.n_params - network.n_smooth)]), error
    file = os.path.join(CACHE, f"fit_semilinear_{hashlib.md5(json.dumps([c[k] for k in FIT] + [k for k in ("inject", "modulated", "compact", "aligned") if c[k]]).encode()).hexdigest()[:10]}.npz")
    if not os.path.exists(file):
        sampler = ParametricSampler(c["m"], omega, c["R"], min(2000, max(1500, int(0.6 * network.n_params))), 800, seed=1,
                                    aligned=c["aligned"])
        params, error = fit_krylov(network, u0, speed, sampler, 2, c["seed"], c["scale_x"], c["scale_a"],
                                   iterations=c["fit_iterations"], verbose=False, time_limit=1800)
        np.savez(file, params=params, error=error)
    data = np.load(file)
    if data["error"] > 3e-3:
        raise RuntimeError(f"initial fit failed: relative error {data['error']:.2e}")
    return data["params"], float(data["error"])


def boundary_error(c, network, params, ref):
    # for a = 0: the error that the wrong boundary values of p alone cause, i.e. the norm of the solution of the linear wave
    # equation with zero initial values and the trace of the network as Dirichlet data
    d, z = ref.domain, jnp.concatenate([jnp.array(ref.domain.x[:, ref.domain.B]), jnp.zeros((c["m"], len(ref.domain.B)))])
    if not np.all(np.isfinite(params)):
        return np.full(c["frames"], np.nan)
    trace = np.array([np.asarray(network.values(q, z)[0][:, 0]) for q in params])
    trace = trace - trace[0]  # the initial value is the same in all runs
    integral = np.concatenate([[0 * trace[0]], np.cumsum((trace[1:] + trace[:-1]) / 2, axis=0)]) * c["T"] / c["N"]

    def data(table):
        def f(_, t):
            out = np.zeros(len(d.mass))
            out[d.B] = table[int(round(t / c["T"] * c["N"]))]
            return out
        return f
    solution = d.solve(data(integral), data(trace), c["T"], c["N"], c["N"] // c["frames"])
    return np.array([ref.norm(d.fields(psi, p)) for _, psi, p in solution])


def run(config, results):
    c, omega, u0, speed, network = setup(config)
    params, fit_error = fitted(c, omega, u0, speed, network)
    sampler = ParametricSampler(c["m"], omega, c["R"], c["n_interior"], c["n_boundary"], seed=c["node_seed"],
                                graded=c["graded"], pool=c["pool"], aligned=c["aligned"])
    mi = MidpointWave(network, params, speed, sampler, c["eps"], c["gauss_steps"], c["refresh"], c["alpha"],
                      beta=c["beta"], max_rejections=c["max_rejections"], max_refresh=c["max_refresh"], mixed=c["mixed"],
                      nonlinearity=nonlinearity(c), split=c["split"], persist=c["persist"])
    every_step = mi.integrate(c["N"], c["T"], c["N"], verbose=True)
    frames = every_step[::c["N"] // c["frames"]]
    tag = hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    file = os.path.join(CACHE, f"frames_semilinear_{tag}.npy")
    np.save(file, np.array(frames))
    a = evaluation_parameters(c)
    ref, exact = extrapolated(c, a)
    _, midpoint = reference(c, c["N"], a)
    x = jnp.array(ref.domain.x)
    u = np.array([[np.asarray(network.values(q, jnp.concatenate([x, jnp.repeat(jnp.array(b)[:, None], x.shape[1], axis=1)]))[0])
                   for q in frames[1:]] for b in a.T])
    # relative to the L2 norm of the initial value, which is the same for all a (the energy decreases by g only)
    size = np.sqrt(np.sum(np.asarray(u0(x)) ** 2, axis=1) @ ref.domain.mass)
    now = ref.norm(exact)
    relative = lambda v, w: (ref.norm(v - w) / now).tolist()  # (K, frames)
    trace = np.array([[ref.domain.boundary_norms(v[:, 0]) for v in row] for row in u])  # L2, H^{1/2}, H1
    boundary = boundary_error(c, network, every_step, ref) / now[0]
    steps = {k: [float("%.4g" % h.get(k, np.nan)) for h in mi.history] for k in ("seconds", "gn", "rejected", "defect", "check",
                                                                                  "interior", "boundary", "refreshes", "parts")}
    out = {"config": config, "n_params": network.n_params, "fit_error": fit_error, "runtime": mi.runtime,
           "t": (np.arange(1, c["frames"] + 1) * c["T"] / c["frames"]).tolist(), "parameters": a.T.tolist(),
           "error": relative(u, exact), "error_network": relative(u, midpoint), "error_time": relative(midpoint, exact),
           "effect_of_a": relative(exact, exact[:1]), "size": (now / size).tolist(),
           "trace": trace.tolist(), "from_boundary": boundary.tolist(), "steps": steps, "frames_file": file}
    with open(results, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(out) + "\n")
    e = 100 * np.array(out["error"])
    pc = lambda v: " ".join("%.2f" % q for q in v)
    print(json.dumps(config), "\n  %d parameters, fit %.1e, %.0f s, GN %.1f, rejected %.1f | error rms %s | worst %s | time step %s | effect of a %s"
          % (network.n_params, fit_error, mi.runtime, np.nanmean(steps["gn"]), np.nanmean(steps["rejected"]),
             pc(np.sqrt(np.mean(e ** 2, axis=0))), pc(e.max(axis=0)), pc(100 * np.max(out["error_time"], axis=0)),
             pc(100 * np.max(out["effect_of_a"], axis=0))), flush=True)


if __name__ == "__main__":
    memory_guard()
    if sys.argv[1] == "reference":  # python semilinear.py reference '{...}': only the reference solutions
        c = {**DEFAULTS, **json.loads(sys.argv[2])}
        extrapolated(c, evaluation_parameters(c)), reference(c, c["N"], evaluation_parameters(c))
        sys.exit()
    for text in sys.argv[2:]:
        if not done(sys.argv[1], json.loads(text)):
            run(json.loads(text), sys.argv[1])
