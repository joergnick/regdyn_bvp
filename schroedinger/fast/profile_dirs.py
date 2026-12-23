import os, sys, pickle, time, threading
import numpy as np
import fast_scheme as F
Q, G, M, jnp, jax = F.Q, F.G, F.M, F.jnp, F.jax
import run_qr  # noqa: F401
fr = pickle.load(open(G.frames_file(2.0 ** -10, 640), "rb"))[7]
w, act = np.asarray(fr[:M.N_PARAMS]), np.asarray(fr[M.N_PARAMS:])
tau = 0.4 / 640
nodes, weights, cells = Q.build_nodes(Q.packet_data(w, act))
wj, aj = jnp.array(w), jnp.array(act)
ch = list(F.chunks(nodes, weights, 4096))
jax.block_until_ready(F.volume_dirs(wj, wj, aj, tau, *ch[0]))
t = time.time()
for nd, wt in ch: jax.block_until_ready(F.volume_dirs(wj, wj, aj, tau, nd, wt))
print(f"dirs sequential blocking: {time.time() - t:.2f} s")
t = time.time(); jax.block_until_ready([F.volume_dirs(wj, wj, aj, tau, nd, wt) for nd, wt in ch]); print(f"dirs all dispatched: {time.time() - t:.2f} s")
Js = [np.asarray(F.volume_dirs(wj, wj, aj, tau, nd, wt)[0]) for nd, wt in ch]
t = time.time()
for J in Js:
    A, B = J.real, J.imag; AB = np.concatenate([A, B]); H = AB.T @ AB; X = A.T @ B
print(f"gram numpy: {time.time() - t:.2f} s")
t0 = time.process_time(); t = time.time()
for nd, wt in ch: jax.block_until_ready(F.volume_dirs(wj, wj, aj, tau, nd, wt))
print(f"dirs cpu/wall {(time.process_time() - t0) / (time.time() - t):.1f} cores")
t0 = time.process_time(); t = time.time()
for J in Js:
    A, B = J.real, J.imag; AB = np.concatenate([A, B]); H = AB.T @ AB; X = A.T @ B
print(f"gram cpu/wall {(time.process_time() - t0) / (time.time() - t):.1f} cores")
