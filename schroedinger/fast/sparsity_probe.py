import os, sys, pickle, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qr_integrator"))
import numpy as np
import qr_scheme as Q
import run_qr  # noqa: F401
G, M, jnp = Q.G, Q.M, Q.jnp
eps, N, k = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
fr = pickle.load(open(G.frames_file(eps, N), "rb"))[k]
w, act = np.asarray(fr[:M.N_PARAMS]), np.asarray(fr[M.N_PARAMS:])
tau = G.T_RUN / N
nodes, weights, cells = Q.build_nodes(Q.packet_data(w, act))
print(f"{nodes.shape[1]} nodes, {cells} cells, active packets {int(act.sum())}")
norms = []
for nd, wt in Q.chunks(nodes, weights):
    B, r = Q.volume_rows(jnp.array(w), jnp.array(w), jnp.array(act), tau, nd, wt)
    B = np.asarray(B).reshape(B.shape[0], M.K_MAX, -1)  # 18 free per packet?
    norms.append(np.sqrt((B ** 2).sum(2)))
Nm = np.concatenate(norms)  # rows x packets
colmax = Nm.max(0) + 1e-300
for tol in (1e-8, 1e-12, 1e-16):
    sig = Nm > tol * colmax[None, :]
    print(f"tol {tol:g}: density {sig.mean():.3f}, mean packets per row {sig.sum(1).mean():.1f}, max {sig.sum(1).max()}")
