import sys

# Eigenvalues of the parts of the Gauss-Newton matrix G = Re(J^H J) of the grid scheme at states of a restart of
# the stored default run (eps, N) from frame k0 (same trajectory as diagnose_divergence_grid): volume over R^2,
# volume over the walls (subtracted: exterior = R^2 - walls), boundary (Gamma); each is positive semidefinite in exact
# arithmetic. usage: python diagnose_gram_parts.py eps N k0 step1,step2,...
import numpy as np

import diagnose_divergence_grid as D

G, M, jnp, jax = D.G, D.M, D.jnp, D.jax
vmap = jax.vmap


@jax.jit
def parts(w, active, tau, theta=0.5, alpha=1.0):
    m = active[:, None, None]
    _, _, dU, dL, qx, qy = vmap(M.tangents)(w.reshape(M.K_MAX, M.P_PACKET), M.RHOS)
    dU, dL = dU * m[..., None], dL * m[..., None]
    ef = (qx, qy)
    Mj = M.moments(ef, ef, "exterior")
    J = dU / tau - 1j * theta * dL
    Jb = dU / tau
    idx = M.FREE_IDX
    r2 = M.re_separable(J, J, Mj["x"], Mj["y"]).reshape(M.N_PARAMS, M.N_PARAMS)[idx][:, idx]
    wall = M.re_separable(J, J, Mj["x_wall"], Mj["y_wall"]).reshape(M.N_PARAMS, M.N_PARAMS)[idx][:, idx]
    bnd = M.boundary_inner(Jb, ef, Jb, ef, Mj, alpha).reshape(M.N_PARAMS, M.N_PARAMS)[idx][:, idx]
    ev = lambda A: jnp.linalg.eigvalsh(0.5 * (A + A.T))
    return dict(r2=ev(r2), wall=ev(wall), bnd=ev(bnd), ext=ev(r2 - wall), total=ev(r2 - wall + bnd),
                sym=jnp.max(jnp.abs(r2 - wall + bnd - (r2 - wall + bnd).T)))


@jax.jit
def cancellation(w, active, tau, theta=0.5):
    # R^2 part of G: the entries Re sum_abcd conj(J_ja..) Hx Hy J_ib.. and the sums of the moduli of their terms
    # (eps_machine times that sum bounds the rounding error of an entry; Hx, Hy themselves are not exact either)
    m = active[:, None, None]
    _, _, dU, dL, qx, qy = vmap(M.tangents)(w.reshape(M.K_MAX, M.P_PACKET), M.RHOS)
    dU, dL = dU * m[..., None], dL * m[..., None]
    Mj = M.moments((qx, qy), (qx, qy), "exterior")
    J = dU / tau - 1j * theta * dL
    idx = M.FREE_IDX
    entry = M.re_separable(J, J, Mj["x"], Mj["y"]).reshape(M.N_PARAMS, M.N_PARAMS)[idx][:, idx]
    aJ = jnp.abs(J) + 0j
    absum = M.re_separable(aJ, aJ, jnp.abs(Mj["x"]) + 0j, jnp.abs(Mj["y"]) + 0j).reshape(M.N_PARAMS, M.N_PARAMS)[idx][:, idx]
    # the polynomial coefficients of J against the values: max |coefficient| per packet parameter
    return entry, absum, jnp.max(jnp.abs(J), axis=(2, 3))


def main(eps, N, k0, steps, T=G.T_RUN):
    frames0 = D.Q.base_frames(eps, N)
    w, active = np.array(frames0[k0][:M.N_PARAMS]), np.array(frames0[k0][M.N_PARAMS:])
    step, _ = M.make_step(with_rejected=True)
    tau = T / N
    act = jnp.array(active)
    n = k0 * (N // int(round(T / 0.05)))
    reg = eps ** 2 / tau ** 2
    print(f"1.5 reg = {1.5 * reg:.3f}")
    while n < max(steps):
        if n + 1 in steps:  # the state before step n + 1
            p = {k: np.asarray(v) for k, v in parts(jnp.array(w), act, tau).items()}
            print(f"before step {n + 1}: " + " | ".join(
                f"{k}: min {p[k][0]:.2e} max {p[k][-1]:.2e} #<0 {np.sum(p[k] < 0)}" for k in
                ("r2", "wall", "bnd", "ext", "total")) + f" | asym {float(p['sym']):.1e}", flush=True)
            e, a, cmax = (np.asarray(v) for v in cancellation(jnp.array(w), act, tau))
            ratio = a / np.maximum(np.abs(e), 1e-300)
            bound = 1.1e-16 * a
            print(f"  R^2 part: max |entry| {np.max(np.abs(e)):.2e}, max sum|terms| {np.max(a):.2e}, "
                  f"cancellation sum|terms| / |entry|: median {np.median(ratio):.1e}, 99% {np.quantile(ratio, 0.99):.1e}, "
                  f"max {np.max(ratio):.1e}; rounding bound eps * sum|terms|: max {np.max(bound):.2e}, "
                  f"Frobenius {np.linalg.norm(bound):.2e}; asymmetry of the R^2 part {np.max(np.abs(e - e.T)):.2e}; "
                  f"max |poly coefficient of J| {np.max(cmax):.1e}", flush=True)
            W = w.reshape(M.K_MAX, M.P_PACKET)
            jj = np.unravel_index(np.argmax(bound), bound.shape)
            fi = M.FREE_IDX
            pa, pb = divmod(int(fi[jj[0]]), M.P_PACKET), divmod(int(fi[jj[1]]), M.P_PACKET)
            print(f"  largest bound at packets {pa[0]}, {pb[0]} (parameters {D.NAMES[pa[1]]}, {D.NAMES[pb[1]]}); "
                  f"Re alpha {W[pa[0], 0:2] ** 2 + M.RHOS[pa[0]]}, {W[pb[0], 0:2] ** 2 + M.RHOS[pb[0]]}", flush=True)
        w = np.array(step(jnp.array(w), act, tau, eps, jnp.array(w))[0])
        n += 1


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), [int(s) for s in sys.argv[4].split(",")])
