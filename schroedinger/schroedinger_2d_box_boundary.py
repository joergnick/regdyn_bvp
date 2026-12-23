import json
import os.path
import pickle
import sys
import time

from NN_complex import make_forward_re_im, make_laplacian_jacobian_re_im
from schroedinger_2d_slit_nn import ThetaSchroedingerNN2D
import schroedinger_2d_box as box
from jax import numpy as jnp
import numpy as np

# The box experiment of schroedinger_2d_box (same pulse, network, initial value, quadrature, theta 1/2, GN 10,
# damping 1, Jacobian recomputed every iteration), but the Gauss-Newton iteration minimizes the boundary values
# themselves instead of their time difference: per step
#     ||(u_{n+1} - u_n)/tau - i Delta (theta u_{n+1} + (1 - theta) u_n)||^2_Omega + ||u_{n+1}||^2_Gamma
#         + alpha ||d_tan u_{n+1}||^2_Gamma + 1/2 eps^2/tau^2 |p - p_n|^2,
# i.e. lambda_dampening = 0 as in integrators.ImplicitHeat2D, but without its weight 1/tau^2 on the boundary terms
# (ThetaSchroedingerNN2D with lambda_dampening = 0 and the boundary weights multiplied by tau^2).
# usage: python schroedinger_2d_box_boundary.py run eps N  |  python schroedinger_2d_box_boundary.py plot

RESULTS = os.path.join(box.FOLDER, "results_box_boundary.jsonl")


def tag(eps, N, n_nodes):
    return "boundary_" + box.tag(eps, N, n_nodes)


def boundary_norm(u_b, wb):
    return float(jnp.sqrt(jnp.sum(wb[:, 0] * jnp.abs(u_b) ** 2)))


def run(eps, N, n_nodes=10, n_frames=10):
    forward, param_count = make_forward_re_im(2, box.HIDDEN, jnp.tanh, box.DEPTH)
    batched = make_laplacian_jacobian_re_im(2, box.HIDDEN, box.DEPTH)
    start = time.time()
    params = box.initial_params(forward, param_count, batched)
    fit_time = time.time() - start
    tau = box.T_END / N
    xx, w, xb, wb, tangent = box.quadrature(n_nodes)
    integrator = ThetaSchroedingerNN2D(params, forward, eps, 10, lambda_dampening=0.0, alpha=1.0, damping=1.0,
                                       recompute_jacobian=True, batched=batched,
                                       quadrature=(xx, w, xb, tau ** 2 * wb, tangent))
    print(f"box, boundary values minimized: network {box.DEPTH} x {box.HIDDEN}, {param_count} parameters; "
          f"eps = {eps}, N = {N}", flush=True)
    start = time.time()
    saved = integrator.integrate(N, box.T_END, save_frames=n_frames)
    runtime = time.time() - start
    frames = [np.asarray(params)] + [np.asarray(p) for p in saved]
    with open(os.path.join(box.CACHE, f"nn_box_frames_{tag(eps, N, n_nodes)}.pickle"), "wb") as f:
        pickle.dump(frames, f)
    ts = [box.T_END * i / n_frames for i in range(n_frames + 1)]
    errors, norms, boundary = [], [], []
    for t, p in zip(ts, frames):
        if np.all(np.isfinite(p)):
            q = jnp.array(p).ravel()
            u = forward(q, box.X_REF)[0]
            errors.append(box.l2(u - box.exact(box.X_REF, t)))
            norms.append(box.l2(u))
            boundary.append(boundary_norm(forward(q, xb)[0], wb))
        else:
            errors.append(float("nan"))
            norms.append(float("nan"))
            boundary.append(float("nan"))
    print(" t    | error     | norm   | ||u||_Gamma", flush=True)
    for t, e, n, b in zip(ts, errors, norms, boundary):
        print(f"{t:.2f} | {e:.3e} | {n:.4f} | {b:.2e}", flush=True)
    print(f"integration: {runtime:.1f} s", flush=True)
    metrics = {"tag": tag(eps, N, n_nodes), "eps": eps, "N": N, "n_nodes": n_nodes, "params": int(param_count),
               "t": ts, "error": errors, "norm": norms, "boundary_norm": boundary, "runtime": runtime,
               "fit_time": fit_time, "fit_error": errors[0], "gn_ratios": integrator.gn_ratios}
    with open(RESULTS, "a") as f:
        f.write(json.dumps(metrics) + "\n")
    return metrics


def plots(n_nodes=10):
    box.plots(n_nodes, RESULTS, f"convergence_box_boundary_q{n_nodes}",
              rf"network ${box.DEPTH} \times {box.HIDDEN}$, boundary values minimized ($\lambda = 0$, "
              r"no weight $1/\tau^2$)")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(float(sys.argv[2]), int(sys.argv[3]))
    else:
        plots()
