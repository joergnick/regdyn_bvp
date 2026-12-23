import json
import os.path
import pickle
import sys
import time

from NN_complex import make_forward_re_im, make_laplacian_jacobian_re_im
from schroedinger_1d import FOLDER_2D as FOLDER
from schroedinger_2d_slit import SLIT, STRIP
from schroedinger_2d_slit_nn import BOX, ThetaSchroedingerNN2D, initial_params
import jax
from jax import jit, numpy as jnp
import numpy as np
import scipy.linalg
import scipy.linalg.blas

jax.config.update("jax_enable_x64", True)

# Single slit with the network of schroedinger_2d_slit_nn and the fixed integrator (theta 1/2, GN 10, damping 1,
# Jacobian recomputed every iteration), with a quadrature of Omega that is adapted in every time step, in the spirit of
# the dynamical sampling of Bon, Caris, Mula (arXiv:2505.11938): the samples follow the tangent space of the
# parametrization at the current parameters. Every panel of quadrature_omega carries the coarse Gauss-Legendre rule
# (n_coarse x n_coarse nodes); at the start of every step the R panels with the largest leverage
#     s_K = sum_{rows i in K} a_i^T S^{-1} a_i,   S = system matrix at p_n (coarse rule),  a_i = row of the Jacobian
# (the discrete Christoffel function of the tangent space, summed per panel) get the fine rule (n_fine x n_fine) for
# this step. R is fixed, so the number of nodes (and all array shapes) is the same in every step. The quadrature is
# frozen during the Gauss-Newton iterations of a step. The boundary rule is the one of n_fine.
# usage: python schroedinger_2d_slit_adaptive.py eps N R [n_coarse n_fine]

CHUNK = 1024


def panels(panel=0.5):
    # the rectangles of quadrature_omega: (x_lo, x_hi, y_lo, y_hi), in its order
    x0, x1, y0, y1 = BOX
    d, a = STRIP / 2, SLIT / 2

    def edges(breaks):
        out = []
        for lo, hi in zip(breaks[:-1], breaks[1:]):
            e = np.linspace(lo, hi, int(np.ceil((hi - lo) / panel - 1e-9)) + 1)
            out += list(zip(e[:-1], e[1:]))
        return out

    full_y = edges([y0, -a, a, y1])
    blocks = [(edges([x0, -d]), full_y), (edges([-d, d]), edges([-a, a])), (edges([d, x1]), full_y)]
    return np.array([(xa, xb, ya, yb) for ex, ey in blocks for xa, xb in ex for ya, yb in ey])


def panel_rule(rects, n):
    # tensor Gauss-Legendre rule with n x n nodes on every rectangle: nodes (len(rects), 2, n^2), weights (., n^2)
    t, w = np.polynomial.legendre.leggauss(n)
    cx, hx = (rects[:, 0] + rects[:, 1]) / 2, (rects[:, 1] - rects[:, 0]) / 2
    cy, hy = (rects[:, 2] + rects[:, 3]) / 2, (rects[:, 3] - rects[:, 2]) / 2
    X = cx[:, None, None] + hx[:, None, None] * t[None, :, None]
    Y = cy[:, None, None] + hy[:, None, None] * t[None, None, :]
    X, Y = np.broadcast_arrays(X, Y)
    W = (hx * hy)[:, None, None] * w[None, :, None] * w[None, None, :]
    return np.stack([X.reshape(len(rects), -1), Y.reshape(len(rects), -1)], axis=1), W.reshape(len(rects), -1)


class AdaptiveQuadrature:
    def __init__(self, n_coarse=5, n_fine=10, R=180, panel=0.5):
        self.rects = panels(panel)
        self.coarse = panel_rule(self.rects, n_coarse)
        self.fine = panel_rule(self.rects, n_fine)
        self.R, self.n_coarse, self.n_fine = R, n_coarse, n_fine
        K = len(self.rects)
        self.M = (K - R) * n_coarse ** 2 + R * n_fine ** 2
        self.pad = -self.M % CHUNK

    def nodes(self, refined):
        # nodes (2, M + pad) and sqrt of the weights (M + pad, 1) with the fine rule on the panels refined (bool, K)
        x = np.concatenate([self.coarse[0][~refined].transpose(1, 0, 2).reshape(2, -1),
                            self.fine[0][refined].transpose(1, 0, 2).reshape(2, -1)], axis=1)
        w = np.concatenate([self.coarse[1][~refined].ravel(), self.fine[1][refined].ravel()])
        x = np.concatenate([x, np.repeat(x[:, :1], self.pad, axis=1)], axis=1)
        w = np.concatenate([w, np.zeros(self.pad)])
        return jnp.array(x), jnp.array(np.sqrt(w)).reshape(-1, 1)

    def coarse_nodes(self):
        # the coarse rule on all panels, padded, and the panel of every (unpadded) node
        K, m = self.coarse[1].shape
        pad = -K * m % CHUNK
        x = self.coarse[0].transpose(1, 0, 2).reshape(2, -1)
        x = np.concatenate([x, np.repeat(x[:, :1], pad, axis=1)], axis=1)
        w = np.concatenate([self.coarse[1].ravel(), np.zeros(pad)])
        return jnp.array(x), jnp.array(np.sqrt(w)).reshape(-1, 1), np.repeat(np.arange(K), m)


def make_adaptive_step(it, tau):
    # the step of ThetaSchroedingerNN2D (batched host path, recompute_jacobian) with the volume nodes as arguments
    fn, xb, wb, theta, lam, alpha = it.fn, it.xx_border, it.w_border, it.theta, it.lambda_dampening, it.alpha
    batched = it.batched
    rows = jnp.arange(xb.shape[1])
    reg = it.reg_eps ** 2 / tau ** 2

    def tangential(grad):
        return grad[rows, it.tangent]

    def gram(J, weights):
        return jnp.real(J).T @ (weights * jnp.real(J)) + jnp.imag(J).T @ (weights * jnp.imag(J))

    def project(J, weights, r):
        return jnp.real(J).T @ (weights[:, 0] * jnp.real(r)) + jnp.imag(J).T @ (weights[:, 0] * jnp.imag(r))

    @jit
    def volume_rows(p, xx, sw):
        # sqrt(w) [Re J; Im J], rows interleaved per chunk of CHUNK nodes
        chunks = (xx.reshape(2, -1, CHUNK).transpose(1, 0, 2), sw.reshape(-1, CHUNK, 1))
        _, A = jax.lax.scan(lambda c, ch: (c, ch[1] * batched[1](p, ch[0], 1 / tau, -1j * theta)), None, chunks)
        return A.reshape(-1, p.shape[0])

    @jit
    def boundary(p):
        jac_b = fn["du"](p, xb) / tau
        jac_t = tangential(fn["dgrad"](p, xb)) / tau
        return jac_b, jac_t, gram(jac_b, wb) + alpha * gram(jac_t, wb)

    @jit
    def start_values(p0, xx):
        u0, lap0 = batched[0](p0, xx)
        return u0, lap0, fn["u"](p0, xb), tangential(fn["grad"](p0, xb))

    @jit
    def residuals(p, p0, jac_b, jac_t, u0, lap0, u0_b, ut0_b, xx, sw):
        u, lap = batched[0](p, xx)
        r = (u - u0) / tau - 1j * theta * lap - 1j * (1 - theta) * lap0
        r_b = (fn["u"](p, xb) - lam * u0_b) / tau
        r_t = (tangential(fn["grad"](p, xb)) - lam * ut0_b) / tau
        rest = project(jac_b, wb, r_b) + alpha * project(jac_t, wb, r_t) + 0.5 * reg * (p - p0)
        v = (sw[:, 0] * r).reshape(-1, 1, CHUNK)
        return jnp.concatenate([jnp.real(v), jnp.imag(v)], axis=1).reshape(-1), rest

    def system(p, xx, sw):
        A = np.asarray(volume_rows(p, xx, sw))
        jac_b, jac_t, bnd = boundary(p)
        G = scipy.linalg.blas.dsyrk(1.0, A.T)
        G = np.triu(G) + np.triu(G, 1).T + np.asarray(bnd) + 1.5 * reg * np.eye(p.shape[0])
        return A, jac_b, jac_t, G

    def leverage(p, xx, sw, owner, n_panels):
        # s_K = sum over the rows of panel K of a_i^T S^{-1} a_i = |L^{-1} a_i|^2 (S = L L^T), coarse rule
        A, _, _, G = system(p, xx, sw)
        L = scipy.linalg.cholesky(G, lower=True)
        h = np.sum(scipy.linalg.solve_triangular(L, A.T, lower=True) ** 2, axis=0)
        h = h.reshape(-1, 2, CHUNK).sum(axis=1).ravel()[:len(owner)]  # Re and Im row of every node
        return np.bincount(owner, weights=h, minlength=n_panels)

    def step(p0, xx, sw, gauss_steps=10):
        p0 = np.asarray(p0).ravel()
        start = start_values(jnp.asarray(p0), xx)
        p = p0
        updates = []
        for k in range(gauss_steps):
            try:
                A, jac_b, jac_t, G = system(jnp.asarray(p), xx, sw)
                factor = scipy.linalg.cho_factor(G)
            except (np.linalg.LinAlgError, ValueError):  # diverged (non-finite or indefinite system matrix)
                return np.full_like(p0, np.nan), np.nan
            rv, rest = residuals(jnp.asarray(p), jnp.asarray(p0), jac_b, jac_t, *start, xx, sw)
            update = scipy.linalg.cho_solve(factor, -(A.T @ np.asarray(rv) + np.asarray(rest)))
            updates.append(np.linalg.norm(update))
            p = p + update
        return p, updates[-1] / updates[0]

    return step, leverage


def solve_adaptive(eps, N, R, n_coarse=5, n_fine=10, hidden_size=20, depth=4, T=0.5, n_frames=10, alpha=1.0):
    forward, param_count = make_forward_re_im(2, hidden_size, jnp.tanh, depth)
    batched = make_laplacian_jacobian_re_im(2, hidden_size, depth)
    params = initial_params(forward, param_count, hidden_size, 200, name="tanh_re_im", depth=depth, batched=batched)
    it = ThetaSchroedingerNN2D(params, forward, eps, 10, alpha=alpha, damping=1.0, n_nodes=n_fine,
                               recompute_jacobian=True, batched=batched)
    quad = AdaptiveQuadrature(n_coarse, n_fine, R)
    xc, swc, owner = quad.coarse_nodes()
    K = len(quad.rects)
    tau = T / N
    step, leverage = make_adaptive_step(it, tau)
    print(f"adaptive quadrature: {K} panels, {n_coarse} x {n_coarse} nodes, the {R} panels of largest leverage "
          f"{n_fine} x {n_fine}: {quad.M} nodes in Omega ({K * n_fine ** 2} for {n_fine} x {n_fine} everywhere), "
          f"{xb_count(it)} on Gamma; eps = {eps}, N = {N}", flush=True)
    tag = (f"tanh_re_im_hs{hidden_size}_d{depth}_adaptive_q{n_coarse}_{n_fine}_R{R}_alpha{alpha}_T{T}_N{N}_eps{eps}"
           f"_GN10_damp1.0_recompute")
    p = np.asarray(params).ravel()
    frames, ratios, covered, centers = [p], [], [], []
    start = time.time()
    for n in range(N):
        s = leverage(jnp.asarray(p), xc, swc, owner, K)
        refined = np.zeros(K, dtype=bool)
        refined[np.argsort(s)[-R:]] = True
        covered.append(float(s[refined].sum() / s.sum()))
        centers.append(refined)
        xx, sw = quad.nodes(refined)
        p, ratio = step(p, xx, sw)
        ratios.append(float(ratio))
        if n % 10 == 0:
            print(f"step {n}, GN ratio {ratio:.2e}, leverage on the refined panels {covered[-1]:.3f}", flush=True)
        if (n + 1) % (N // n_frames) == 0:
            frames.append(p)
        if not np.all(np.isfinite(p)):
            print(f"diverged at step {n}", flush=True)
            frames += [np.full_like(p, np.nan)] * (n_frames + 1 - len(frames))
            break
    runtime = time.time() - start
    print(f"integration: {runtime:.1f} s", flush=True)
    with open(os.path.expanduser(f"~/.cache/regdyn_bvp/nn_slit_frames_{tag}.pickle"), "wb") as f:
        pickle.dump([np.array(q).reshape(-1, 1) for q in frames], f)
    refined_count = np.array(centers).sum(axis=0)  # how often every panel was refined
    np.save(os.path.expanduser(f"~/.cache/regdyn_bvp/nn_slit_refined_{tag}.npy"), np.array(centers))
    metrics = {"tag": tag, "eps": eps, "N": N, "R": R, "n_coarse": n_coarse, "n_fine": n_fine, "nodes": quad.M,
               "runtime": runtime, "gn_ratios": ratios, "leverage_covered": covered,
               "panels_ever_refined": int((refined_count > 0).sum())}
    with open(os.path.join(FOLDER, "results_2d_adaptive.jsonl"), "a") as f:
        f.write(json.dumps(metrics) + "\n")
    return metrics


def xb_count(it):
    return it.xx_border.shape[1]


if __name__ == "__main__":
    args = sys.argv[1:]
    solve_adaptive(float(args[0]), int(args[1]), int(args[2]), *[int(a) for a in args[3:5]])
