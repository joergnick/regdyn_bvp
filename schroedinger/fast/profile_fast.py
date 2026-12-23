import os, sys, pickle, time
import numpy as np
import fast_scheme as F
Q, G, M, jnp, jax = F.Q, F.G, F.M, F.jnp, F.jax
import run_qr  # noqa: F401
eps, N, k = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
fr = pickle.load(open(G.frames_file(eps, N), "rb"))[k]
w, act = np.asarray(fr[:M.N_PARAMS]), np.asarray(fr[M.N_PARAMS:])
tau = G.T_RUN / N
nodes, weights, cells = Q.build_nodes(Q.packet_data(w, act), Q.packet_data(w, act))
wj, aj = jnp.array(w), jnp.array(act)
for size in (2048, 4096, 8192):
    ch = list(F.chunks(nodes, weights, size))
    jax.block_until_ready(F.volume_dirs(wj, wj, aj, tau, *ch[0]))
    t = time.time(); out = [F.volume_dirs(wj, wj, aj, tau, nd, wt) for nd, wt in ch]; jax.block_until_ready(out); td = time.time() - t
    Js = [np.asarray(J) for J, r in out]
    t = time.time()
    H = np.zeros((F.K * F.ND,) * 2, complex)
    for J in Js: H += J.conj().T @ J
    th = time.time() - t
    t = time.time()
    for J in Js:
        Jr = np.ascontiguousarray(np.concatenate([J.real, J.imag], 1)); Hr = Jr.T @ Jr
    tr = time.time() - t
    print(f"chunk {size}: {nodes.shape[1]} nodes; directions (jax) {td:.2f} s, complex J^H J {th:.2f} s, real [ReJ ImJ]^T[..] {tr:.2f} s")
F.gauss_newton_update(w, w, act, tau, eps)
t = time.time(); F.gauss_newton_update(w, w, act, tau, eps); print(f"full update {time.time() - t:.2f} s")
