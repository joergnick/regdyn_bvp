import pickle
import sys
import time

import numpy as np

import qr_scheme as Q

# Checks of qr_scheme against the closed-form scheme on stored frames of the grid study (default run eps, N):
# 1. pointwise u and Delta u of the packets against M._u_laplace (closed-form polynomial factors)
# 2. the quadrature Gram matrix G_q = B^T B and right-hand side B^T r against the closed-form system (G, Re J^H r)
#    (w = w0 = the frame: r = -i Delta u0); number of nodes and time
# usage: python check_quadrature.py eps N k [k ...]
G, M, jnp = Q.G, Q.M, Q.jnp


def main(eps, N, ks):
    frames = pickle.load(open(G.frames_file(eps, N), "rb"))
    _, system = M.make_step()
    tau = G.T_RUN / N
    for k in ks:
        w, active = np.asarray(frames[k][:M.N_PARAMS]), np.asarray(frames[k][M.N_PARAMS:])
        # 1. pointwise values
        rng = np.random.default_rng(0)
        pts = np.stack([rng.uniform(-6, 3, 2000), rng.uniform(-3, 3, 2000)])
        pts = pts[:, ~((np.abs(pts[0]) <= 0.5) & (np.abs(pts[1]) >= 1))]
        ref = np.asarray(M._u_laplace(jnp.array(w), jnp.array(active), jnp.array(pts)))
        F = np.asarray((Q._fields_all(jnp.array(w).reshape(M.K_MAX, M.P_PACKET), jnp.array(M.RHOS),
                                      jnp.array(pts[0] - M.CX), jnp.array(pts[1])) * active[None, :, None]).sum(1))
        e_u = np.max(np.abs(F[:, 0] - ref[0])) / np.max(np.abs(ref[0]))
        e_l = np.max(np.abs(F[:, 1] - ref[1])) / np.max(np.abs(ref[1]))
        # 2. Gram matrix and right-hand side
        t0 = time.time()
        nodes, weights, cells = Q.build_nodes(Q.packet_data(w, active))
        t_tree = time.time() - t0
        wj, aj = jnp.array(w), jnp.array(active)
        acc = jnp.zeros((Q.NF, Q.NF + 1))
        acc = Q.normal_add(acc, *Q.gamma_rows(wj, wj, aj, tau))
        t0 = time.time()
        for nd, wt in Q.chunks(nodes, weights):
            acc = Q.normal_add(acc, *Q.volume_rows(wj, wj, aj, tau, nd, wt))
        acc = np.asarray(acc)
        t_rows = time.time() - t0
        Gq, gq = acc[:, :Q.NF], -acc[:, Q.NF]
        Gc, rc = system(wj, wj, wj, aj, tau)
        Gc, rc = np.asarray(Gc)[M.FREE_IDX][:, M.FREE_IDX], np.asarray(rc)[M.FREE_IDX]
        dG = np.abs(Gq - Gc)
        diag = np.abs(np.diag(Gc))
        rel_entry = dG / np.sqrt(np.outer(diag, diag) + 1e-300)
        re_al = np.asarray(w).reshape(M.K_MAX, M.P_PACKET)[:, 0:2] ** 2 + M.RHOS[:, None]
        print(f"frame {k} (t = {0.05 * k:.2f}), max Re alpha {re_al[active > 0].max():.1f}: pointwise u rel err "
              f"{e_u:.1e}, Delta u {e_l:.1e} | {cells} cells, {nodes.shape[1]} nodes (tree {t_tree:.2f} s, rows "
              f"{t_rows:.1f} s) | ||G_q - G||/||G|| {np.linalg.norm(dG) / np.linalg.norm(Gc):.2e}, max |dG_ij| / "
              f"sqrt(G_ii G_jj) {rel_entry.max():.2e}, ||G|| {np.linalg.norm(Gc, 2):.2e} | rhs rel err "
              f"{np.linalg.norm(gq - rc) / np.linalg.norm(rc):.2e} | eig min G_q {np.linalg.eigvalsh(Gq)[0]:.2e}, "
              f"closed form {np.linalg.eigvalsh(Gc)[0]:.2e}", flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]), [int(v) for v in sys.argv[3:]])
