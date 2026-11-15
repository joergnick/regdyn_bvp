import os.path

from NN_complex import make_forward_complex
import jax
from jax import jit, vmap, random, numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import pickle

jax.config.update("jax_enable_x64", True)

FOLDER = os.path.dirname(os.path.abspath(__file__))
FOLDER_1D = os.path.join(FOLDER, "1d_plots")
FOLDER_2D = os.path.join(FOLDER, "2d_plots")

# 1D linear Schrödinger equation on [-pi, pi] with homogeneous Dirichlet boundary conditions:
#     i u_t = - u_xx,     u(-pi) = u(pi) = 0.
# The network weights are complex, so the network represents a complex valued function of a real variable x.
# Since the activation (sin) is holomorphic, the network is holomorphic in the parameters, which allows to use
# complex Jacobians (holomorphic=True) in the Gauss-Newton iterations.


def dirichlet_mode(x, k):
    # Eigenfunctions of -d^2/dx^2 on [-pi, pi] with Dirichlet bc, eigenvalue k^2/4
    return jnp.sin(k * (x + jnp.pi) / 2)


def schroedinger_initial_condition(x):
    return (dirichlet_mode(x[0], 1) + 0.5 * dirichlet_mode(x[0], 3)).astype(jnp.complex128)


def schroedinger_exact_solution(x, t):
    return (jnp.exp(-1j * t / 4) * dirichlet_mode(x[0], 1)
            + 0.5 * jnp.exp(-1j * 9 * t / 4) * dirichlet_mode(x[0], 3))


def quad_grid_1d(vertices, resolution_quad, quad_type):
    # Returns the quadrature nodes (1, M) and the quadrature weights (M, 1), including the step size h
    num_eval_points = {"trapezoid": resolution_quad, "simpson": 2 * resolution_quad - 1}
    xx_quad = jnp.linspace(vertices[0][0], vertices[1][0], num_eval_points[quad_type]).reshape(1, -1)
    h = jnp.abs(vertices[1][0] - vertices[0][0]) / (resolution_quad - 1)
    if quad_type == "trapezoid":
        weights_1d = jnp.ones(resolution_quad).at[jnp.array([0, -1])].set(0.5)
    elif quad_type == "simpson":
        weights_1d = 1/6*jnp.array([1, 4] + [2 * (i % 2 + 1) for i in range(2*(resolution_quad-2))] + [1])
    else:
        raise ValueError("quad_type must be trapezoid or simpson")
    return xx_quad, h * weights_1d.reshape(-1, 1)


def fit_initial_condition(forward, params, xx_quad, quad_weights, target_function, iter_steps, eps=1.0):
    # Levenberg-Marquardt for min_p ||u(p) - u_0||^2_{L2} with complex parameters.
    # Normal equations: (J^H W J + eps^2 I) dp = J^H W (u_0 - u(p)).
    # The damping eps is decreased after accepted steps and increased after rejected ones.
    target = target_function(xx_quad).reshape(1, -1)

    def loss(p):
        return jnp.sum(quad_weights.T * jnp.abs(target - forward(p, xx_quad)) ** 2)

    def proposal(p, eps):
        jac = jnp.squeeze(jax.jacfwd(forward, holomorphic=True)(p, xx_quad))
        res = target - forward(p, xx_quad)
        system_matrix = jac.conj().T @ (quad_weights * jac) + eps ** 2 * jnp.eye(p.shape[0])
        rhs = ((res * quad_weights.T) @ jac.conj()).T
        return p + jnp.linalg.solve(system_matrix, rhs)

    loss, proposal = jit(loss), jit(proposal)
    current_loss = loss(params)
    for k in range(iter_steps):
        params_new = proposal(params, eps)
        new_loss = loss(params_new)
        if new_loss < current_loss:
            params, current_loss, eps = params_new, new_loss, max(eps / 2, 1e-8)
        else:
            eps = min(eps * 4, 1e4)
        if k % 500 == 0:
            print(f"LM step {k}, L2 error: {jnp.sqrt(current_loss):.3e}, eps: {eps:.1e}")
    return params


class ThetaSchroedinger1D:
    # Regularized theta-scheme for i u_t = -u_xx. theta=1: implicit Euler, theta=0.5: Crank-Nicolson, which
    # conserves the L2 norm in the time-discrete setting. Every time step solves
    #     min_p  ||(u(p)-u(p0))/tau - i*theta*u_xx(p) - i*(1-theta)*u_xx(p0)||^2_{L2}
    #            + w_b |(u(p) - lambda*u(p0))/tau|^2_{boundary} + 1/2 eps^2/tau^2 |p-p0|^2
    # with Gauss-Newton iterations, where the Jacobian is frozen at p0 (as in ImplicitHeat2D).
    # boundary_weight w_b = 0 drops the boundary terms (e.g. for decaying solutions on a truncated domain).
    def __init__(self, vertices, xx_plot, resolution_quad, params, forward, reg_eps, gauss_iter_steps,
                 theta=0.5, lambda_dampening=0, quad_type="simpson", boundary_weight=1.0):
        if len(vertices[0]) != 1:
            raise ValueError("dimension must be 1")

        self.params = params
        self.forward = forward
        self.xx_plot = xx_plot
        self.reg_eps = reg_eps
        self.gauss_iter_steps = gauss_iter_steps
        self.theta = theta
        self.lambda_dampening = lambda_dampening
        self.boundary_weight = boundary_weight

        self.xx_quad, self.quad_weights = quad_grid_1d(vertices, resolution_quad, quad_type)
        self.border_mask = jnp.logical_or(self.xx_quad[0] == vertices[0][0], self.xx_quad[0] == vertices[1][0])

    def make_step(self, tau):
        def dxx_forward(p, x):
            # The network is complex valued, but x is real: forward mode differentiation handles this.
            u = lambda xi: self.forward(p, xi.reshape(1, 1))[0, 0]
            return vmap(jax.jacfwd(jax.jacfwd(u)))(x[0])

        xx_border = self.xx_quad[:, self.border_mask]

        def step(params):
            params0 = params
            eval_dparam = 1/tau*jnp.squeeze(jax.jacfwd(self.forward, holomorphic=True)(params0, self.xx_quad))
            eval_dparam_dxx = jnp.squeeze(jax.jacfwd(dxx_forward, holomorphic=True)(params0, self.xx_quad))
            eval_impl = eval_dparam - 1j * self.theta * eval_dparam_dxx
            sys_l2_interior = eval_impl.conj().T @ (self.quad_weights * eval_impl)

            eval_dparam_border = eval_dparam[self.border_mask, :]
            sys_l2_border = self.boundary_weight * eval_dparam_border.conj().T @ eval_dparam_border

            system_matrix = (sys_l2_interior + sys_l2_border
                             + 3/2.0*self.reg_eps**2/tau**2*jnp.eye(params.shape[0]))
            c, low = jax.scipy.linalg.cho_factor(system_matrix)

            u0 = self.forward(params0, self.xx_quad)
            u0_dxx = dxx_forward(params0, self.xx_quad).reshape(1, -1)
            u0_border = self.forward(params0, xx_border)

            for k in range(self.gauss_iter_steps):
                diff_quot = 1/tau*(self.forward(params, self.xx_quad) - u0)
                eval_dxx_stage = dxx_forward(params, self.xx_quad).reshape(1, -1)
                rhs_eval_l2_interior = (diff_quot - 1j*self.theta*eval_dxx_stage
                                        - 1j*(1-self.theta)*u0_dxx)
                rhs_l2_interior = ((self.quad_weights.T * rhs_eval_l2_interior) @ eval_impl.conj()).T

                rhs_eval_border = 1/tau*(self.forward(params, xx_border) - self.lambda_dampening*u0_border)
                rhs_border = self.boundary_weight * (rhs_eval_border @ eval_dparam_border.conj()).T

                rhs_reg = 1/2.0*self.reg_eps**2/tau**2*(params - params0)
                rhs = -rhs_l2_interior - rhs_border - rhs_reg
                params = params + jax.scipy.linalg.cho_solve((c, low), rhs)

            return params

        return jit(step)

    def integrate(self, steps, time_bound, return_values=False, save_frames=4):
        if return_values:
            saved_p = np.zeros((self.params.shape[0], save_frames), dtype=np.complex128)

        tau = time_bound*1.0/steps
        step = self.make_step(tau)
        save_interval = steps//save_frames
        if not steps % save_interval == 0:
            raise ValueError("save_frames must be compatible with number of steps")
        for i in range(0, steps):
            self.params = step(self.params)
            if i % 100 == 0:
                print(f"integration step {i}")
            if return_values and (i+1) % save_interval == 0:
                saved_p[:, (i+1)//save_interval-1] = self.params.ravel()

        if return_values:
            return saved_p


def l2_error(u, v, resolution_plot):
    return jnp.sqrt(2*jnp.pi / resolution_plot) * jnp.linalg.norm(jnp.ravel(u) - jnp.ravel(v))


def initial_params(nn_forward, param_count, vertices, hidden_size, resolution_quad=100, quad_type="simpson"):
    file_name = os.path.join(FOLDER, f"saved_params/params_schroedinger_initial_hs{hidden_size}.pickle")
    if os.path.exists(file_name):
        with open(file_name, "rb") as f:
            return pickle.load(f)

    # Large imaginary parts give exponentially growing activations (|sin(a+ib)| ~ cosh(b)), hence we start close
    # to real parameters.
    key_re, key_im = random.split(random.PRNGKey(0))
    params = (random.normal(key_re, (param_count, 1), dtype=jnp.float64)
              + 0.1j * random.normal(key_im, (param_count, 1), dtype=jnp.float64))
    xx_quad, quad_weights = quad_grid_1d(vertices, resolution_quad, quad_type)
    params = fit_initial_condition(nn_forward, params, xx_quad, quad_weights, schroedinger_initial_condition, 3000)
    with open(file_name, "wb") as f:
        pickle.dump(params, f)
    return params


def solve_schroedinger_1d_dirichlet_bc():
    N = 256
    T = 1
    resolution_plot = 200
    resolution_quad = 100
    hidden_size = 6
    vertices = jnp.array([[-jnp.pi], [jnp.pi]])
    # With the Jacobian frozen at p0, the Gauss-Newton iterations diverge for eps <= 1e-3 (tested with N=256)
    eps = 1e-2
    gauss_steps = 10

    xx_plot = jnp.linspace(vertices[0][0], vertices[1][0], resolution_plot).reshape(1, -1)

    nn_forward, param_count = make_forward_complex(1, hidden_size)
    params = initial_params(nn_forward, param_count, vertices, hidden_size)

    learned_f = nn_forward(params, xx_plot)
    print("Error after fitting:", l2_error(learned_f, schroedinger_initial_condition(xx_plot), resolution_plot))

    integrator = ThetaSchroedinger1D(vertices, xx_plot, resolution_quad, params, nn_forward, eps, gauss_steps,
                                     theta=0.5, lambda_dampening=0, quad_type="simpson")
    saved_p = integrator.integrate(N, T, return_values=True, save_frames=4)

    learned_sol = nn_forward(integrator.params, xx_plot).ravel()
    exact_sol = schroedinger_exact_solution(xx_plot, T)
    print("Solution error:", l2_error(learned_sol, exact_sol, resolution_plot))
    print("L2 norm at t=0:", l2_error(learned_f, 0, resolution_plot), " at t=T:", l2_error(learned_sol, 0, resolution_plot))

    Ts = [T * (i + 1) / saved_p.shape[1] for i in range(saved_p.shape[1])]
    errors = [l2_error(nn_forward(jnp.array(saved_p[:, [i]]), xx_plot).ravel(),
                       schroedinger_exact_solution(xx_plot, Ts[i]), resolution_plot) for i in range(len(Ts))]
    print("Errors at times", Ts, ":", errors)

    # Rows: Re, Im, |u|. Columns: t = 0 and the saved frames
    x = xx_plot[0]
    frames = [params] + [jnp.array(saved_p[:, [i]]) for i in range(saved_p.shape[1])]
    times = [0] + Ts
    fig, axes = plt.subplots(3, len(times), figsize=(4 * len(times), 9), sharex=True, sharey="row")
    for j, (p_j, t_j) in enumerate(zip(frames, times)):
        u_j = nn_forward(p_j, xx_plot).ravel()
        u_ex = schroedinger_exact_solution(xx_plot, t_j)
        for i, (part, name) in enumerate(zip([jnp.real, jnp.imag, jnp.abs], ["Re u", "Im u", "|u|"])):
            ax = axes[i, j]
            ax.plot(x, part(u_j), label="network")
            ax.plot(x, part(u_ex), "--", label="exact")
            ax.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
            if i == 0:
                ax.set_title(f"t = {t_j}")
            if j == 0:
                ax.set_ylabel(name)
    axes[0, 0].legend()
    fig.suptitle(f"1D Schrödinger equation, N = {N}, eps = {eps}")
    fig.tight_layout()
    plt.savefig(os.path.join(FOLDER, f"solution_schroedinger_1d_N{N}_eps{eps}.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    solve_schroedinger_1d_dirichlet_bc()
