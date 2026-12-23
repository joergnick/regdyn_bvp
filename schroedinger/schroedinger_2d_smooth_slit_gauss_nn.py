import os.path
import pickle
import sys
import time

from NN_complex import make_forward_re_im
import schroedinger_2d_smooth_slit as slit
import schroedinger_2d_smooth_slit_semiclassical as semiclassical
from schroedinger_2d_slit_nn import ThetaSchroedingerNN2D, fit_initial_condition_2d
import jax
from jax import numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

# Gaussian times network on the smooth slit (semiclassical problem of schroedinger_2d_smooth_slit_semiclassical): one
# packet
#     u(x) = exp(-alpha_1 (x - b_1)^2 - alpha_2 (y - b_2)^2 + p . (x - b) + zeta) N(x - b),
# alpha_k = a_k^2 + RHO + i g_k (decay >= RHO, chirp g), b real, p and zeta complex, N a tanh network (DEPTH x HIDDEN,
# complex output) of the coordinates relative to the center: the momentum p carries the fast oscillation exp(i k x)
# exactly, the network only shapes the envelope (splitting at the walls, boundary conditions). u_0: the Gaussian part
# = u_0 exactly, the network (all weights random, as in schroedinger_2d_slit_nn.initial_params) fitted to N = 1 by
# Levenberg-Marquardt, i.e. u fitted to u_0 on the quadrature nodes with the Gaussian part fixed (cached).
# Integrator of schroedinger_2d_slit_nn (theta 1/2, GN 10, damping 1, Jacobian recomputed every iteration, L2 + H1
# seminorm on Gamma = the walls and the box), the operator A = DIFFUSION Delta - V / DELTA (autodiff derivatives).
# usage: python schroedinger_2d_smooth_slit_gauss_nn.py run eps N [n_nodes]

HIDDEN = int(os.environ.get("GNN_HIDDEN", 16))
DEPTH = int(os.environ.get("GNN_DEPTH", 2))
RHO = float(os.environ.get("GNN_RHO", 0.1))
N_GAUSS = 12  # b (2), a (2), g (2), Re p, Im p (2 each), Re zeta, Im zeta
problem = semiclassical
FOLDER = problem.FOLDER


def make_forward():
    net, n_net = make_forward_re_im(2, HIDDEN, jnp.tanh, DEPTH)

    def forward(params, x):
        # u at the points x (2, M) -> (1, M) complex
        q = params.ravel()
        b, a, g = q[0:2], q[2:4], q[4:6]
        p, zeta = q[6:8] + 1j * q[8:10], q[10] + 1j * q[11]
        alpha = a ** 2 + RHO + 1j * g
        d = x - b[:, None]
        exponent = -alpha[0] * d[0] ** 2 - alpha[1] * d[1] ** 2 + p[0] * d[0] + p[1] * d[1] + zeta
        return (jnp.exp(exponent) * net(q[N_GAUSS:], d)[0]).reshape(1, -1)

    return jax.jit(forward), N_GAUSS + n_net


def initial_params(forward, n_params, xx, w, n_nodes, fit_steps=200, seed=0):
    # the Gaussian part = u_0; the network: random weights (scales of schroedinger_2d_slit_nn.initial_params), then
    # Levenberg-Marquardt on the network parameters for u = u_0 on the quadrature nodes (cached)
    file = os.path.join(slit.CACHE, f"gauss_nn{problem.NAME}_u0_h{HIDDEN}_d{DEPTH}_rho{RHO:g}_q{n_nodes}"
                                    f"_it{fit_steps}_seed{seed}.pickle")
    if os.path.exists(file):
        with open(file, "rb") as f:
            return pickle.load(f)
    alpha = np.broadcast_to(problem.ALPHA, 2)
    gauss = jnp.array(np.concatenate([problem.Q0, np.sqrt(alpha - RHO), [0.0, 0.0], [0.0, 0.0], problem.K0,
                                      [problem.LOG_AMP, 0.0]]))
    h = HIDDEN
    scales = np.concatenate([np.ones(3 * h)] + [np.r_[np.full(h * h, 1 / np.sqrt(h)), np.ones(h)]
                                                 for _ in range(DEPTH - 1)] + [np.full(2 * h, 1 / np.sqrt(h)), [1.0, 1.0]])
    net = scales * jax.random.normal(jax.random.PRNGKey(seed), (len(scales),), dtype=jnp.float64)
    net = fit_initial_condition_2d(jax.jit(lambda q, x: forward(jnp.concatenate([gauss, q.ravel()]), x)),
                                   net.reshape(-1, 1), xx, w, problem.initial_condition, fit_steps)
    params = jnp.concatenate([gauss, net.ravel()]).reshape(-1, 1)
    assert params.shape[0] == n_params
    with open(file, "wb") as f:
        pickle.dump(params, f)
    return params


def tag(eps, N, n_nodes):
    return f"gauss_nn_fit{problem.NAME}_h{HIDDEN}_d{DEPTH}_rho{RHO:g}_q{n_nodes}_N{N}_eps{eps:g}_GN10_damp1.0_recompute"


def frames_file(eps, N, n_nodes):
    return os.path.join(slit.CACHE, f"{tag(eps, N, n_nodes)}.pickle")


def run(eps, N, n_nodes=5):
    forward, n_params = make_forward()
    xx, w, xb, wb, tangent = slit.quadrature(n_nodes)
    params = initial_params(forward, n_params, xx, w, n_nodes)
    operator = (problem.DIFFUSION, lambda x: problem.scaled_potential(x[0], x[1]))
    integrator = ThetaSchroedingerNN2D(params, forward, eps, 10, alpha=1.0, damping=1.0, recompute_jacobian=True,
                                       quadrature=(xx, w, xb, wb, tangent), operator=operator)
    print(f"Gaussian x network {DEPTH} x {HIDDEN} ({n_params} parameters), {integrator.xx.shape[1]} nodes in Omega "
          f"(padded), {xb.shape[1]} on Gamma; eps = {eps}, N = {N}, T = {problem.T_END}", flush=True)
    start = time.time()
    saved = integrator.integrate(N, problem.T_END, save_frames=problem.N_FRAMES)
    runtime = time.time() - start
    frames = [np.asarray(params)] + [np.asarray(p) for p in saved]
    with open(frames_file(eps, N, n_nodes), "wb") as f:
        pickle.dump(frames, f)
    print(f"integration: {runtime:.1f} s", flush=True)
    return frames, runtime


def evaluate():
    forward, _ = make_forward()
    return lambda p, x: forward(jnp.array(p).ravel(), x)[0]


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(float(sys.argv[2]), int(sys.argv[3]), *[int(a) for a in sys.argv[4:5]])
