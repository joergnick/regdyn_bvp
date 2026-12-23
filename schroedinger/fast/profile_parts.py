import os, sys, pickle, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qr_integrator"))
import numpy as np
import qr_scheme as Q
import run_qr  # noqa: F401
G, M, jnp, jax = Q.G, Q.M, Q.jnp, Q.jax
eps, N, k = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
fr = pickle.load(open(G.frames_file(eps, N), "rb"))[k]
w, act = np.asarray(fr[:M.N_PARAMS]), np.asarray(fr[M.N_PARAMS:])
tau = G.T_RUN / N
t = time.time(); nodes, weights, cells = Q.build_nodes(Q.packet_data(w, act), Q.packet_data(w, act)); print("tree", time.time() - t, nodes.shape[1])
wj, aj = jnp.array(w), jnp.array(act)
ch = list(Q.chunks(nodes, weights))
jax.block_until_ready(Q.volume_rows(wj, wj, aj, tau, *ch[0]))
t = time.time(); out = [Q.volume_rows(wj, wj, aj, tau, nd, wt) for nd, wt in ch]; jax.block_until_ready(out); tr = time.time() - t
t = time.time(); Bs = [np.asarray(B) for B, r in out]; tc = time.time() - t
t = time.time()
Gm = np.zeros((Q.NF, Q.NF))
for B in Bs: Gm += B.T @ B
tg = time.time() - t
Bfull = np.concatenate(Bs)
t = time.time(); G2 = Bfull.T @ Bfull; tg2 = time.time() - t
print(f"rows (jax) {tr:.2f} s, to numpy {tc:.2f} s, BtB chunked {tg:.2f} s, BtB one gemm {tg2:.2f} s, rows {Bfull.shape}")
# cost of jacfwd vs fields only
F = jax.jit(lambda nd: Q._fields_all(wj.reshape(M.K_MAX, M.P_PACKET), jnp.array(M.RHOS), nd[0], nd[1]))
jax.block_until_ready(F(ch[0][0]))
t = time.time(); jax.block_until_ready([F(nd) for nd, _ in ch]); print(f"fields only (no jacobian) {time.time() - t:.2f} s")
