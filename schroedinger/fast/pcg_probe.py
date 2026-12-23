# Lagged preconditioner probe: from a stored frame, run a few steps with the fast step, recording every Gauss-Newton
# point; then for each point solve its least-squares problem by preconditioned CGLS with the Cholesky factor of the
# FIRST point (lag 0, 1, 2, ... updates) and count iterations to reach the refined direct solution to 1e-10.
# usage: python pcg_probe.py eps N frame steps
import sys, pickle, numpy as np
import fast_scheme as F
Q, G, M, jnp = F.Q, F.G, F.M, F.jnp
import run_qr  # noqa: F401
eps, N, k, steps = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
tau = 0.4 / N; c = 1.5 * eps ** 2 / tau ** 2
fr = pickle.load(open(G.frames_file(eps, N), "rb"))[k]
w, act = np.asarray(fr[:M.N_PARAMS]), np.asarray(fr[M.N_PARAMS:])
points = []
for n in range(steps):
    w0 = w.copy()
    for it in range(2):
        points.append((w.copy(), w0.copy()))
        w = w + F.gauss_newton_update(w, w0, act, tau, eps)

def system(w, w0):
    nodes, weights, _ = Q.build_nodes(Q.packet_data(w, act), Q.packet_data(w0, act))
    Gm, g, rows = F.normal_equations(w, w0, act, tau, nodes, weights)
    return Gm, g, rows, (w - w0) / 3, nodes

def apply_J(rows, x):  # J x for the volume (complex per chunk), Gamma (real), regularization rows (sqrt(c) x)
    C, (Bg, rg), kept = rows
    y = C @ x
    return [F.j_times(A, B, y) for A, B, r in kept], Bg @ x, np.sqrt(c) * x

def apply_JT(rows, s):
    C, (Bg, rg), kept = rows
    acc = np.zeros(F.K * F.ND, complex)
    for (A, B, r), sv in zip(kept, s[0]):
        acc += F.jh_times(A, B, sv)
    return (C.conj().T @ acc).real + Bg.T @ s[1] + np.sqrt(c) * s[2]

Gm0, _, _, _, _ = system(*points[0])
fac0 = F.factor(Gm0, c)
for i, (wp, w0p) in enumerate(points):
    Gm, g, rows, d, nodes = system(wp, w0p)
    fac = F.factor(Gm, c)
    x_ref = F.solve_with(fac, g - c * d)
    x_ref = x_ref + F.solve_with(fac, F.ls_gradient(wp, w0p, act, tau, None, None, x_ref, rows) - c * (d + x_ref))
    C, (Bg, rg), kept = rows
    b = ([-r for A, B, r in kept], -rg, -np.sqrt(c) * d)  # right-hand side of the stacked least-squares problem
    x = F.solve_with(fac0, g - c * d)  # start: lagged preconditioner applied to the normal-equation rhs
    Jx = apply_J(rows, x)
    s = ([bv - jv for bv, jv in zip(b[0], Jx[0])], b[1] - Jx[1], b[2] - Jx[2])
    r_ = apply_JT(rows, s); z = F.solve_with(fac0, r_); p = z.copy(); gam = r_ @ z
    hist = [np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref)]
    for itn in range(40):
        q = apply_J(rows, p)
        qq = sum(np.vdot(v, v).real for v in q[0]) + q[1] @ q[1] + q[2] @ q[2]
        al = gam / qq
        x = x + al * p
        s = ([sv - al * qv for sv, qv in zip(s[0], q[0])], s[1] - al * q[1], s[2] - al * q[2])
        r_ = apply_JT(rows, s); z = F.solve_with(fac0, r_); gn = r_ @ z
        p = z + gn / gam * p; gam = gn
        hist.append(np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref))
        if hist[-1] < 1e-10:
            break
    print(f"point {i} (lag {i} updates, {nodes.shape[1]} nodes): CGLS iterations to 1e-10: {len(hist) - 1}; "
          f"history {' '.join(f'{h:.0e}' for h in hist[:8])}", flush=True)
