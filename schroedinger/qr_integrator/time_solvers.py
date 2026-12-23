import pickle
import sys
import time

import numpy as np

import qr_scheme as Q

# Time of one Gauss-Newton iteration split into its parts, for the three solvers on the same quadrature rows, on a
# stored frame (w = w0 = the frame, tau = T / N): tree, rows only, QR accumulation (TSQR) + back substitution,
# B^T B accumulation + SVD (cutoff) / + Cholesky; and the differences of the three du.
# usage: python time_solvers.py eps N frame
G, M, jnp, jax = Q.G, Q.M, Q.jnp, Q.jax


def timed(f, *a):
    out = f(*a)
    jax.block_until_ready(out)  # compiled now
    t0 = time.time()
    out = f(*a)
    jax.block_until_ready(out)
    return out, time.time() - t0


def main(eps, N, k):
    import run_qr  # noqa: F401  (frames of the QR runs)
    frames = pickle.load(open(G.frames_file(eps, N), "rb"))
    w, active = np.asarray(frames[k][:M.N_PARAMS]), np.asarray(frames[k][M.N_PARAMS:])
    tau, c, d = G.T_RUN / N, 1.5 * eps ** 2 / (G.T_RUN / N) ** 2, np.zeros(Q.NF)
    t0 = time.time()
    nodes, weights, cells = Q.build_nodes(Q.packet_data(w, active))
    t_tree = time.time() - t0
    wj, aj = jnp.array(w), jnp.array(active)
    chunks = list(Q.chunks(nodes, weights))
    gam = Q.gamma_rows(wj, wj, aj, tau)
    rows0 = Q.volume_rows(wj, wj, aj, tau, *chunks[0])
    jax.block_until_ready(rows0)

    def rows_only():
        out = []
        for nd, wt in chunks:
            out.append(Q.volume_rows(wj, wj, aj, tau, nd, wt)[1])
        return out

    _, t_rows = timed(lambda: rows_only())

    def accumulate(add, acc):
        acc = add(acc, *gam)
        for nd, wt in chunks:
            acc = add(acc, *Q.volume_rows(wj, wj, aj, tau, nd, wt))
        return acc

    start_qr = jnp.concatenate([np.sqrt(c) * jnp.eye(Q.NF), jnp.zeros((Q.NF, 1))], axis=1)
    acc_qr, t_qr = timed(lambda: accumulate(Q.tsqr_add, start_qr))
    acc_n, t_n = timed(lambda: accumulate(Q.normal_add, jnp.zeros((Q.NF, Q.NF + 1))))
    du_qr, s_qr = timed(lambda: Q.solve(acc_qr, c, d, "qr"))
    du_svd, s_svd = timed(lambda: Q.solve(acc_n, c, d, "normal"))
    du_ch, s_ch = timed(lambda: Q.solve(acc_n, c, d, "cholesky"))
    nrm = float(jnp.linalg.norm(du_qr))
    print(f"eps {eps:g}, N {N}, frame {k} (t = {0.05 * k:.2f}): {nodes.shape[1]} nodes, {cells} cells, "
          f"{len(chunks)} chunks of {Q.CHUNK} nodes, c = {c:.3g}")
    print(f"  tree {t_tree:.2f} s | rows only {t_rows:.2f} s")
    print(f"  QR:       rows + TSQR {t_qr:6.2f} s, back substitution {s_qr:.3f} s -> {t_qr + s_qr:6.2f} s")
    print(f"  SVD:      rows + B^T B {t_n:6.2f} s, SVD solve          {s_svd:.3f} s -> {t_n + s_svd:6.2f} s")
    print(f"  Cholesky: rows + B^T B {t_n:6.2f} s, Cholesky solve     {s_ch:.3f} s -> {t_n + s_ch:6.2f} s")
    print(f"  |du_QR| {nrm:.3e}; |du_SVD - du_QR| / |du_QR| {float(jnp.linalg.norm(du_svd - du_qr)) / nrm:.2e}, "
          f"|du_Cholesky - du_QR| / |du_QR| {float(jnp.linalg.norm(du_ch - du_qr)) / nrm:.2e}", flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
