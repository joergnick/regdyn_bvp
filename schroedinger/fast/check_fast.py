# fast_scheme against qr_scheme on stored frames of the QR study: (1) the analytic Jacobian against jacfwd on one
# chunk, (2) one Gauss-Newton update du (w one step away from w0) against the TSQR update, with times.
# usage: python check_fast.py eps N k [k ...]
import os, sys, pickle, time
import numpy as np
import fast_scheme as F
Q, G, M, jnp, jax = F.Q, F.G, F.M, F.jnp, F.jax
import run_qr  # noqa: F401  (frames of the QR runs)

eps, N = float(sys.argv[1]), int(sys.argv[2])
tag = os.environ.get("FRAMES_SETUP")
frames = pickle.load(open(G.frames_file(eps, N), "rb"))
tau = G.T_RUN / N
for k in map(int, sys.argv[3:]):
    w0, act = np.asarray(frames[k][:M.N_PARAMS]), np.asarray(frames[k][M.N_PARAMS:])
    w = w0 + (np.asarray(frames[k + 1][:M.N_PARAMS]) - w0) / (N // 8)
    nodes, weights, cells = Q.build_nodes(Q.packet_data(w, act), Q.packet_data(w0, act))
    nd, wt = next(Q.chunks(nodes, weights))
    B, r = Q.volume_rows(jnp.array(w), jnp.array(w0), jnp.array(act), tau, nd, wt)
    Ad, Bd, rd = F.volume_dirs(jnp.array(w), jnp.array(w0), jnp.array(act), tau, nd, wt)
    Jr = (np.asarray(Ad) + 1j * np.asarray(Bd)) @ F.direction_map(w, act)
    Ba = np.concatenate([Jr.real, Jr.imag])
    ra = np.concatenate([np.asarray(rd).real, np.asarray(rd).imag])
    B, r = np.asarray(B), np.asarray(r)
    colscale = np.abs(B).max(0) + 1e-300
    print(f"eps {eps:g} N {N} frame {k}: {nodes.shape[1]} nodes; Jacobian max |diff| / column max "
          f"{(np.abs(Ba - B) / colscale).max():.2e}, residual {np.abs(ra - r).max() / np.abs(r).max():.2e}")
    jax.block_until_ready(F.volume_dirs(jnp.array(w), jnp.array(w0), jnp.array(act), tau, *next(F.chunks(nodes, weights))))
    Q.gauss_newton_update(w, w0, act, tau, eps)  # compile
    t = time.time(); du_qr = Q.gauss_newton_update(w, w0, act, tau, eps); t_qr = time.time() - t
    F.gauss_newton_update(w, w0, act, tau, eps)
    t = time.time(); du_f = F.gauss_newton_update(w, w0, act, tau, eps); t_f = time.time() - t
    print(f"  du: QR {t_qr:.2f} s, fast {t_f:.2f} s (x{t_qr / t_f:.1f}); |du_fast - du_QR| / |du_QR| "
          f"{np.linalg.norm(du_f - du_qr) / np.linalg.norm(du_qr):.2e}", flush=True)
