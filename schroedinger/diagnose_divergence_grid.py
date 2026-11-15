import json
import os
import sys
import time

# What happens in the steps where a grid run (schroedinger_2d_slit_gauss_grid, env as convergence_slit_grid) blows
# up: restart from frame k0 of the stored default run (eps, N), optionally perturbed (QSTUDY_PERTURB, QSTUDY_SEED as
# in quadrature_study_grid), advance with the scheme's own step (the trajectory is the one of the run) and record per
# step, from the state before the step:
# - the Gauss-Newton system at w0 (first iteration): singular values of G + 1.5 reg I (largest, smallest, number
#   below the SVD cutoff), the update du1 and its part in the directions of the smallest singular values
# - the update of the scheme (w_new - w0) per packet and parameter type, the GN ratio |du2| / |du1|
# - the residual ||r(w)||^2 of the discrete equation (volume + boundary) at w0 + du1 and at w_new, against the
#   linear model ||r(w0) + J du1||^2
# - the packets: min Re alpha, ||u|| and sum ||u_j|| over R^2 (cancellation), largest ||u_j||
# usage: python diagnose_divergence_grid.py eps N k0 label   (writes 2d_plots/grid/diagnose_<label>.json)
import numpy as np  # noqa: E402

import quadrature_study_grid as Q  # noqa: E402

G, M = Q.G, Q.M
jnp, jax = M.jnp, __import__("jax")
vmap = jax.vmap
NAMES = ["a1", "a2", "b1", "b2", "g1", "g2"] + [f"Re {n}" for n in ["p1", "p2", "zeta"] + [f"c{i}" for i in M.INDICES]] \
        + [f"Im {n}" for n in ["p1", "p2", "zeta"] + [f"c{i}" for i in M.INDICES]]


def residual_parts(w, w0, active, tau, theta=0.5, lam=1.0, alpha=1.0):
    # the residual of the scheme at w (step from w0): volume part and boundary part of ||r||^2
    m = active[:, None, None]
    U, L, qxw, qyw = vmap(M.values)(w.reshape(M.K_MAX, M.P_PACKET), M.RHOS)
    U0, L0, qx0, qy0 = vmap(M.values)(w0.reshape(M.K_MAX, M.P_PACKET), M.RHOS)
    U, L, U0, L0 = U * m, L * m, U0 * m, L0 * m
    eg = (jnp.concatenate([qxw, qx0]), jnp.concatenate([qyw, qy0]))
    Mg = M.moments(eg, eg)
    R_vol = jnp.concatenate([U / tau - 1j * theta * L, -U0 / tau - 1j * (1 - theta) * L0])[:, None]
    Rb = jnp.concatenate([U / tau, -lam * U0 / tau])[:, None]
    return M.volume_inner(R_vol, R_vol, Mg).sum(), M.boundary_inner(Rb, eg, Rb, eg, Mg, alpha).sum()


def packet_norms(w, active):
    # ||u_j||_R^2 per packet and ||u||_R^2
    U, _, qx, qy = vmap(M.values)(w.reshape(M.K_MAX, M.P_PACKET), M.RHOS)
    U = (U * active[:, None, None])[:, None]
    Hx, Hy = M.hankel_r2(*M.pair_form(qx, qx)), M.hankel_r2(*M.pair_form(qy, qy))
    P = M.re_separable(U, U, Hx, Hy)[:, 0, :, 0]
    return jnp.sqrt(jnp.maximum(jnp.diagonal(P), 0)), jnp.sqrt(jnp.maximum(P.sum(), 0))


_, system = M.make_step(with_rejected=True)


@jax.jit
def analyse(w0, active, tau, eps):
    reg = eps ** 2 / tau ** 2
    Gm, rhs = system(w0, w0, w0, active, tau)
    idx = M.FREE_IDX
    A = Gm[idx][:, idx] + 1.5 * reg * jnp.eye(len(idx))
    Uv, sv, Vh = jnp.linalg.svd(A, hermitian=True)
    ev = jnp.linalg.eigvalsh(Gm[idx][:, idx])  # G = Re(J^H J) is positive semidefinite in exact arithmetic
    keep = sv > M.SVD_RCOND * sv[0]
    inv = jnp.where(keep, 1 / sv, 0.0)
    coef = inv * (Uv.T @ -rhs[idx])  # du1 in the singular basis
    du1 = jnp.zeros(M.N_PARAMS).at[idx].set(Vh.T @ coef)
    # part of du1 from the singular values below 1e-8 sv[0] (but kept) and below 1e-6 sv[0]
    small8 = jnp.linalg.norm(jnp.where(keep & (sv < 1e-8 * sv[0]), coef, 0.0))
    small6 = jnp.linalg.norm(jnp.where(keep & (sv < 1e-6 * sv[0]), coef, 0.0))
    r0 = residual_parts(w0, w0, active, tau)
    r1 = residual_parts(w0 + du1, w0, active, tau)
    # linear model: ||r0 + J du||^2 = ||r0||^2 + 2 du . Re(J^H r0) + du^T G du (G without the regularization)
    lin = r0[0] + r0[1] + 2 * du1[idx] @ rhs[idx] + du1[idx] @ (Gm[idx][:, idx] @ du1[idx])
    return dict(eig_min=ev[0], eig_max=ev[-1], n_negative=jnp.sum(ev < 0), sv_max=sv[0], sv_min_kept=jnp.min(jnp.where(keep, sv, jnp.inf)), n_dropped=jnp.sum(~keep),
                n_below_1e8=jnp.sum(keep & (sv < 1e-8 * sv[0])), du1=du1, du1_small8=small8, du1_small6=small6,
                r0_vol=r0[0], r0_bnd=r0[1], r1_vol=r1[0], r1_bnd=r1[1], lin=lin, reg=reg)


@jax.jit
def after(w_new, w0, active, tau):
    r = residual_parts(w_new, w0, active, tau)
    pn, un = packet_norms(w_new, active)
    return r, pn, un


def main(eps, N, k0, label, T=G.T_RUN):
    n_frames = int(round(T / 0.05))
    frames0 = Q.base_frames(eps, N)
    w, active = np.array(frames0[k0][:M.N_PARAMS]), np.array(frames0[k0][M.N_PARAMS:])
    pert = float(os.environ.get("QSTUDY_PERTURB", 0))
    if pert:
        w = w * (1 + pert * np.random.default_rng(int(os.environ.get("QSTUDY_SEED", 0))).standard_normal(w.shape))
    step, _ = M.make_step(with_rejected=True)
    tau, per_frame = T / N, N // n_frames
    box = G.error_box()
    act = jnp.array(active)
    rows = []
    start = time.time()
    for n in range(k0 * per_frame, N):
        w0 = w.copy()
        a = {k: np.asarray(v) for k, v in analyse(jnp.array(w0), act, tau, eps).items()}
        w_new, ratio, rej = step(jnp.array(w0), act, tau, eps, jnp.array(w0))
        w = np.array(w_new)
        finite = bool(np.all(np.isfinite(w)))
        (rv, rb), pn, un = after(jnp.array(w), jnp.array(w0), act, tau) if finite else ((np.nan, np.nan), None, np.nan)
        dw = (w - w0).reshape(M.K_MAX, M.P_PACKET) if finite else np.full((M.K_MAX, M.P_PACKET), np.nan)
        per_packet = np.linalg.norm(dw, axis=1)
        jmax = int(np.nanargmax(per_packet)) if finite else -1
        Wn = w.reshape(M.K_MAX, M.P_PACKET)
        re_al = Wn[:, 0:2] ** 2 + M.RHOS[:, None]
        cen, _ = M.centers(w) if finite else (np.full((M.K_MAX, 2), np.nan), None)
        row = dict(eig_min=float(a["eig_min"]), eig_max=float(a["eig_max"]), n_negative=int(a["n_negative"]),
                   step=n + 1, t=(n + 1) * tau, ratio=float(ratio), rejected=int(rej), finite=finite,
                   sv_max=float(a["sv_max"]), sv_min_kept=float(a["sv_min_kept"]), n_dropped=int(a["n_dropped"]),
                   n_below_1e8=int(a["n_below_1e8"]), du1=float(np.linalg.norm(a["du1"])),
                   du1_small8=float(a["du1_small8"]), du1_small6=float(a["du1_small6"]),
                   dw=float(np.linalg.norm(w - w0)) if finite else float("nan"),
                   r0=float(a["r0_vol"] + a["r0_bnd"]), r0_bnd=float(a["r0_bnd"]),
                   r1=float(a["r1_vol"] + a["r1_bnd"]), lin=float(a["lin"]),
                   r_new=float(rv + rb), r_new_bnd=float(rb), reg=float(a["reg"]),
                   u_norm=float(un), sum_norms=float(np.sum(pn)) if pn is not None else float("nan"),
                   max_norm=float(np.max(pn)) if pn is not None else float("nan"),
                   argmax_norm=int(np.argmax(pn)) if pn is not None else -1,
                   min_re_alpha=float(np.min(re_al[active > 0])) if finite else float("nan"),
                   packet_max_dw=jmax, packet_max_dw_val=float(per_packet[jmax]) if finite else float("nan"),
                   packet_max_dw_center=cen[jmax].tolist() if finite else None,
                   packet_max_dw_param=NAMES[int(np.nanargmax(np.abs(dw[jmax])))] if finite else None,
                   top_packets=[int(j) for j in np.argsort(-np.nan_to_num(per_packet))[:5]])
        rows.append(row)
        print(f"step {n + 1} t {row['t']:.4f} | GN ratio {row['ratio']:.2f} | |du1| {row['du1']:.2e} (sv<1e-8: "
              f"{row['du1_small8']:.1e}, <1e-6: {row['du1_small6']:.1e}) | |dw| {row['dw']:.2e} | ||r||^2 before "
              f"{row['r0']:.2e} lin {row['lin']:.2e} after du1 {row['r1']:.2e} after step {row['r_new']:.2e} | sv "
              f"{row['sv_max']:.1e}..{row['sv_min_kept']:.1e}, dropped {row['n_dropped']} | eig G min {row['eig_min']:.2e} "
              f"({row['n_negative']} < 0), 1.5 reg {1.5 * row['reg']:.2f} | ||u|| {row['u_norm']:.3f} "
              f"sum||u_j|| {row['sum_norms']:.1f} | min Re al {row['min_re_alpha']:.3f} | max dw: packet "
              f"{jmax} {row['packet_max_dw_param']} at {np.round(row['packet_max_dw_center'], 2).tolist() if finite else None}",
              flush=True)
        if finite:
            act_new, drop = G.freeze_outside(w, np.asarray(active, float), box)
            if drop:
                Wr = w.reshape(M.K_MAX, M.P_PACKET)
                for j in drop:
                    Wr[j] = M.INACTIVE
                active = act_new
                act = jnp.array(active)
                print(f"  frozen {drop}", flush=True)
    out = os.path.join(G.FOLDER, f"diagnose_{label}.json")
    with open(out, "w") as f:
        json.dump({"eps": eps, "N": N, "k0": k0, "perturb": pert, "env": Q.VARIANT, "rows": rows,
                   "runtime": time.time() - start}, f)
    print(out, f"{time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
