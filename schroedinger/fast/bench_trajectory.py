# Speed of one Gauss-Newton update, QR (qr_scheme) vs fast, at every stored frame of a QR run (machine otherwise
# idle; each timed after a warm-up call): per frame and summed over the frames (~ the trajectory average).
# usage: python bench_trajectory.py eps N
import sys, pickle, time
import numpy as np
import fast_scheme as F
Q, G, M = F.Q, F.G, F.M
import run_qr  # noqa: F401
eps, N = float(sys.argv[1]), int(sys.argv[2])
frames = pickle.load(open(G.frames_file(eps, N), "rb"))
tau = G.T_RUN / N
tq = tf = 0.0
for k in range(len(frames) - 1):
    w0, act = np.asarray(frames[k][:M.N_PARAMS]), np.asarray(frames[k][M.N_PARAMS:])
    w = w0 + (np.asarray(frames[k + 1][:M.N_PARAMS]) - w0) / (N // 8)
    if not np.all(np.isfinite(w)):
        break
    nodes = Q.build_nodes(Q.packet_data(w, act), Q.packet_data(w0, act))[0].shape[1]
    Q.gauss_newton_update(w, w0, act, tau, eps); F.gauss_newton_update(w, w0, act, tau, eps)
    t = time.time(); a = Q.gauss_newton_update(w, w0, act, tau, eps); q = time.time() - t
    t = time.time(); b = F.gauss_newton_update(w, w0, act, tau, eps); f = time.time() - t
    tq += q; tf += f
    print(f"eps {eps:g} N {N} t {0.05 * k:.2f}: {nodes:6d} nodes, QR {q:6.2f} s, fast {f:5.2f} s, x{q / f:4.1f}, "
          f"du rel. diff {np.linalg.norm(a - b) / np.linalg.norm(a):.1e}", flush=True)
print(f"eps {eps:g} N {N}: summed over the frames QR {tq:.1f} s, fast {tf:.1f} s: x{tq / tf:.1f}")
