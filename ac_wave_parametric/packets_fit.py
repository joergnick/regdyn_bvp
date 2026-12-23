import fcntl
import json
import sys

import numpy as np

from packets import *
from corner_network import problem

# The pulse that runs into the corner, decomposed into many narrow packets: u(x) = sum_k P_k(x - b_k) exp(-|x - b_k|^2 / (2 w_k^2)), P_k of degree 2 for each of
# p, v_1, v_2. Start: centres b_k on a hexagonal grid with spacing h over the support of the pulse, equal widths w much smaller than the pulse,
# coefficients by least squares. Then the integrator of packets.py: b_k, the two widths and all coefficients evolve, integrals in closed form (linear equation).
# usage: python packets_fit.py fit | run results.jsonl '{"w": 0.04, "h": 0.06, "N": 120, "eps": 1e-4, "alpha": 1}' ...
FIT = dict(w=0.04, h=0.06, radius=0.35, ridge=1e-7, kappa=0.0, spread=None, width=None, across=None)
C = dict(omega=270, sigma=0.1, distance=0.6)


def decompose(c):
    # parameters (K, 22), relative L2(Omega) error of the fit on other points
    w, h, r = c["w"], c["h"], c["radius"]
    _, _, u0 = problem({**C, "across": c["across"]})
    center = 0.6 * np.array([np.cos(0.75 * np.pi), np.sin(0.75 * np.pi)])
    i, j = (q.ravel() for q in np.meshgrid(np.arange(-40, 41), np.arange(-40, 41)))
    b = h * np.stack([i + j / 2, np.sqrt(3) / 2 * j], axis=1)
    # packets in the ellipse with the half axes `radius` along the direction of the pulse and radius across / sigma perpendicular to it
    wide, d = r * (c["across"] or C["sigma"]) / C["sigma"], center / 0.6
    b = b[np.hypot(b @ d / r, b @ np.array([-d[1], d[0]]) / wide) < 1] + center
    b = b[~((b[:, 0] > 0) & (b[:, 1] < 0))]
    net = Packets(len(b), "poly", axis=True)

    def design(step, shift):
        g = np.arange(-wide - 4 * w, wide + 4 * w, step) + shift
        x = np.stack([q.ravel() for q in np.meshgrid(g, g)]) + center[:, None]
        x = x[:, ~((x[0] > 0) & (x[1] < 0))]
        s, t = ((x[i][:, None] - b[:, i]) / w for i in (0, 1))
        A = np.exp(-(s ** 2 + t ** 2) / 2)[:, :, None] * np.stack([s ** a * t ** e for a, e in analytic.BASIS], axis=2)
        return A.reshape(len(s), -1), np.asarray(u0(jnp.array(x)))
    A, y = design(w / 3, 0.0)
    G = A.T @ A
    q = scipy.linalg.solve(G + c["ridge"] * np.trace(G) / len(G) * np.eye(len(G)), A.T @ y, assume_a="pos")
    B, z = design(w / 2.3, 0.0017)
    params = np.concatenate([b, np.full((len(b), 2), -np.log(w)), q.reshape(len(b), 6, 3).swapaxes(1, 2).reshape(len(b), 18)], axis=1)
    values = np.asarray(net.values(jnp.array(params.ravel()), jnp.array([[-0.4, -0.33], [0.42, 0.36]]))[0])
    assert np.allclose(values, np.asarray(u0(jnp.array([[-0.4, -0.33], [0.42, 0.36]]))), atol=5e-3), "order of the parameters"
    return net, params, float(np.linalg.norm(B @ q - z) / np.linalg.norm(z))


if __name__ == "__main__" and sys.argv[1] == "fit":
    for w in (0.06, 0.05, 0.04, 0.03):
        for ratio in (1.0, 1.25, 1.5, 1.75, 2.0):
            net, params, e = decompose({**FIT, "w": w, "h": ratio * w})
            print("w %.3f h %.3f K %3d parameters %5d | error %.1e | largest coefficient %.1e" % (w, ratio * w, net.K, net.n_params, e, np.abs(params[:, 4:]).max()), flush=True)


def start(c):
    # c["old"] = K: comparison, the start of packets.py (one wide packet is exactly the pulse, K - 1 others with coefficients 0)
    if c.get("old"):
        net = Packets(c["old"], "poly", axis=True)
        q = initial({**OPTIONS, "K": c["old"], "spread": 0.35, "seed": c["seed"]}, net)
        return net, q, 0.0
    net, q, e = decompose(c)
    return net, q.ravel(), e


def evolve(config, results):
    c = {**OPTIONS, **FIT, **config}
    net, params, fit = start(c)
    s = {**DEFAULTS, "m": 0, "R": c["R"], "T": c["T"], "frames": c["frames"], "kappa": c["kappa"], "N": c["N"]}
    scheme = PacketMidpoint(net, params, c)
    frames = scheme.integrate()
    ref, exact = extrapolated(s, np.zeros((0, 1)))
    midpoint, size = reference(s, c["N"], np.zeros((0, 1)))[1][0], ref.norm(exact[0])[0]
    u = np.array([np.asarray(net.values(q, jnp.array(ref.domain.x))[0]) for q in frames[1:]])
    total, network, alone = (100 * ref.norm(a - b) / size for a, b in ((u, exact[0]), (u, midpoint), (midpoint, exact[0])))
    out = {"config": config, "n_params": net.n_params, "fit_error": fit, "runtime": scheme.runtime, "error": total.tolist(), "network": network.tolist(),
           "error_time": alone.tolist(), "trace": [ref.domain.boundary_norms(v[:, 0]).tolist() for v in u], "history": scheme.history, "params": [np.asarray(q).tolist() for q in frames]}
    with open(results, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(out) + "\n")
    pc = lambda v: " ".join("%.2f" % q for q in v)
    print("RESULT", json.dumps(config), f"{net.n_params} parameters, {scheme.runtime:.0f} s | without time step % {pc(network)} | total {pc(total)}", flush=True)


if __name__ == "__main__" and sys.argv[1] == "run":
    for text in sys.argv[3:]:
        try:
            evolve(json.loads(text), sys.argv[2])
        except Exception as e:
            print("FAILED", text, repr(e), flush=True)
    print("finished", flush=True)
