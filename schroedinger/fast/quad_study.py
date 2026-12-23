# Quadrature convergence of one Gauss-Newton update du (normal equations, Cholesky in numpy) on stored frames of the
# QR study: du for (QR_NODES, QR_CG, QR_CK, QR_TAIL) variants against a fine reference.
# usage: python quad_study.py eps N k [k ...]
import os, sys, pickle, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qr_integrator"))
import numpy as np
import scipy.linalg as sl
import qr_scheme as Q
import run_qr  # noqa: F401
G, M, jnp = Q.G, Q.M, Q.jnp


def set_quad(p, cg, ck, tail):
    Q.QR_NODES, Q.QR_CG, Q.QR_CK, Q.QR_TAIL = p, cg, ck, tail
    Q._T, Q._W = np.polynomial.legendre.leggauss(p)


def du_of(w, w0, act, tau, eps):
    c = 1.5 * eps ** 2 / tau ** 2
    d = (w - w0)[M.FREE_IDX] / 3
    nodes, weights, cells = Q.build_nodes(Q.packet_data(w, act), Q.packet_data(w0, act))
    wj, w0j, aj = jnp.array(w), jnp.array(w0), jnp.array(act)
    Gm = np.zeros((Q.NF, Q.NF)); g = np.zeros(Q.NF)
    t0 = time.time()
    for B, r in [Q.gamma_rows(wj, w0j, aj, tau)] + [Q.volume_rows(wj, w0j, aj, tau, nd, wt) for nd, wt in Q.chunks(nodes, weights)]:
        B, r = np.asarray(B), np.asarray(r)
        Gm += B.T @ B; g -= B.T @ r
    A = Gm + c * np.eye(Q.NF); b = g - c * d
    return sl.cho_solve(sl.cho_factor(A), b), nodes.shape[1], time.time() - t0


eps, N = float(sys.argv[1]), int(sys.argv[2])
frames = pickle.load(open(G.frames_file(eps, N), "rb"))
tau = G.T_RUN / N
variants = [(14, 3, 6, 16), (10, 4, 8, 12), (8, 4, 8, 12), (10, 6, 12, 12), (8, 6, 12, 12), (6, 4, 8, 12),
            (8, 8, 16, 12), (10, 4, 8, 10), (10, 4, 8, 14)]
for k in map(int, sys.argv[3:]):
    fr0, fr1 = frames[k], frames[k + 1]
    # w0 = frame k, w = a later state (frame k+1) as a non-trivial Gauss-Newton point
    w0, act = np.asarray(fr0[:M.N_PARAMS]), np.asarray(fr0[M.N_PARAMS:])
    w = np.asarray(fr1[:M.N_PARAMS])
    w = w0 + (w - w0) / (N // 8)  # about one step away from w0
    res = {}
    for v in variants:
        set_quad(*v)
        res[v] = du_of(w, w0, act, tau, eps)
    ref = res[variants[0]][0]
    print(f"eps {eps:g} N {N} frame {k}: |du_ref| {np.linalg.norm(ref):.3e}")
    for v in variants:
        du, m, t = res[v]
        print(f"  p{v[0]:>2} cg{v[1]} ck{v[2]:>2} tail{v[3]}: {m:7d} nodes, {t:5.1f} s, rel. diff {np.linalg.norm(du - ref) / np.linalg.norm(ref):.2e}", flush=True)
