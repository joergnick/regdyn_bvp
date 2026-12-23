import json, sys, time
import jax
jax.config.update("jax_enable_x64", True)
from jax import numpy as jnp
import numpy as np
import scipy.linalg

from architectures import Gated, Packets
from corner import radial_mesh
from network import Network
from semilinear import DEFAULTS, SemilinearReference

# Which parametrization represents the semilinear corner solution (270 degrees, no bumps) best with n parameters?
# At the times TIMES the reference solution u is fitted (Levenberg-Marquardt, L2(Omega), p = 0 on Gamma), then
#     min_eta |J eta - d_t u|^2_Omega + |(J eta)_p|^2_{H1(Gamma)} + eps^2 |eta|^2,
# the best possible defect of a time step for tau -> 0. Usage: architecture_study.py out.jsonl n iterations name ...

TIMES = (0.4, 0.8, 1.2)


def data():
    c = {**DEFAULTS, "m": 0, "compact": True, "frames": 484, "T": 1.21}
    ref = SemilinearReference(c)
    u = ref.solve(np.zeros(0), 968)  # frames every 0.0025
    d, i = ref.domain, [int(round(t / 0.0025)) - 1 for t in TIMES]
    r, w = np.polynomial.legendre.leggauss(10)
    e = radial_mesh(c["R"], 0.004, 0.1)
    s = ((e[1:] + e[:-1])[:, None] / 2 + np.diff(e)[:, None] / 2 * r).ravel()
    ws = (np.diff(e)[:, None] / 2 * w).ravel()
    zero = 0 * s
    gamma = np.concatenate([[s, zero], [zero, -s]], axis=1), np.concatenate([ws, ws]), np.repeat(np.eye(2), len(s), axis=1)
    keep = d.mass > 0
    return d.x[:, keep], d.mass[keep], u[i][:, keep], ((u[np.array(i) + 1] - u[np.array(i) - 1]) / 0.005)[:, keep], gamma


def candidate(name, n):
    if name == "mlp":
        w = next(w for w in range(60, 3, -1) if Network(0, w, 4, "sin").n_params <= n)
        return Network(0, w, 4, "sin")
    if name == "gated":
        return Gated(next(w for w in range(60, 3, -1) if Gated(w).n_params <= n))
    kind, shape = name.split("_")
    return Packets(n // Packets(1, kind, shape == "axis").per, kind, shape == "axis")


def study(net, name, x, mass, u, ut, gamma, iterations, seed=0):
    x, (xb, wb, tb) = jnp.array(x), gamma
    M, Mb, sw, sb = x.shape[1], xb.shape[1], np.sqrt(mass), np.sqrt(wb)
    al = [jnp.array(np.outer(sw, np.eye(3)[o])) for o in range(3)]
    zero, bzero = jnp.zeros((M, 2, 3)), jnp.zeros((Mb, 2, 3))
    a_b, b_b = jnp.array(np.outer(sb, np.eye(3)[0])), jnp.zeros((Mb, 2, 3)).at[:, :, 0].set((sb * tb).T)
    xb = jnp.array(xb)

    @jax.jit
    def jacobian(q):
        return jnp.concatenate([net._rows(q, x, a, zero) for a in al] + [net._rows(q, xb, a_b, bzero)])

    @jax.jit
    def residual(q):
        v, b = net._values(q, x)[0] - u, net._values(q, xb)[0][:, 0]
        return jnp.concatenate([(sw[:, None] * v).T.ravel(), sb * b])
    size, start = np.sqrt(mass @ np.sum(u ** 2, axis=1)), time.time()
    rng = np.random.default_rng(seed)
    if name in ("mlp", "gated"):
        q = np.asarray(net.init(seed, scale_x=4.0))
    else:  # centres where the solution is large
        density = mass * np.sum(u ** 2, axis=1)
        q = net.init(seed, centers=np.asarray(x).T[rng.choice(M, net.K, p=density / density.sum())] + 0.02 * rng.standard_normal((net.K, 2)))
    r, mu, renew = np.asarray(residual(q)), 1e-1, True
    history = []
    for k in range(iterations):
        J = np.asarray(jacobian(q))
        G, rhs = J.T @ J, J.T @ r
        for _ in range(10):
            A = G.copy()
            A[np.diag_indices_from(A)] += mu
            try:
                new = q - scipy.linalg.cho_solve(scipy.linalg.cho_factor(A, overwrite_a=True), rhs)
                r_new = np.asarray(residual(new))
            except np.linalg.LinAlgError:
                mu *= 10
                continue
            if r_new @ r_new < r @ r:
                q, r, mu = new, r_new, max(mu / 5, 1e-13)
                break
            mu *= 4
        history.append(float(np.linalg.norm(r[:3 * M]) / size))
    fit_time = time.time() - start
    J = np.concatenate([np.asarray(jacobian(q)), np.asarray(net.rows(q, xb, 0 * a_b, b_b))])
    b = np.concatenate([(sw[:, None] * ut).T.ravel(), np.zeros(2 * Mb)])
    S, V = np.linalg.eigh(J.T @ J)
    coef, defects, eta = V.T @ (J.T @ b), {}, {}
    for eps in (1e-3, 1e-4, 1e-5, 1e-6):
        y = V @ (coef / (np.maximum(S, 0) + eps ** 2))
        defects[eps] = float(np.linalg.norm(J @ y - b) / np.linalg.norm(b))
        eta[eps] = float(np.linalg.norm(y))
    return {"n": net.n_params, "fit": history[-1], "history": history, "defect": defects, "eta": eta, "seconds": fit_time,
            "rank_1e-4": int(np.sum(S > 1e-8)), "largest": float(np.sqrt(S[-1])), "zeros_in_gram": float(np.mean(np.abs(J.T @ J) < 1e-12 * S[-1]))}, q


if __name__ == "__main__":
    out, n, iterations = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    x, mass, U, Ut, gamma = data()
    print("nodes", x.shape[1], gamma[0].shape[1], "outside r > 1.1:", [float("%.1e" % (np.abs(v[np.hypot(*x) > 1.1]).max())) for v in U])
    for name in sys.argv[4:]:
        net = candidate(name, n)
        for t, u, ut in zip(TIMES, U, Ut):
            r, q = study(net, name, x, mass, u, ut, gamma, iterations)
            with open(out, "a") as f:
                f.write(json.dumps({"name": name, "t": t, "iterations": iterations, **r}) + "\n")
            print(f"{name:10s} n {r['n']} t {t}: fit {100 * r['fit']:.3f} %, defect of d_t u [%] " + " ".join(f"{100 * v:.2f}" for v in r["defect"].values())
                  + f" | |eta| {r['eta'][1e-4]:.1e}, rank {r['rank_1e-4']}, max sv {r['largest']:.1f}, zeros {100 * r['zeros_in_gram']:.0f} %, {r['seconds']:.0f} s", flush=True)
