import pickle, time, numpy as np
import fast_scheme as F
Q,G,M,jnp,jax=F.Q,F.G,F.M,F.jnp,F.jax
K, ND, S = F.K, F.ND, F.S
import run_qr

def _fused(W, rhos, xp, y, w0f, tau, theta, act, s):
    a, b, g = W[:, 0:2], W[:, 2:4], W[:, 4:6]
    z = W[:, 6:6 + M.NZ] + 1j * W[:, 6 + M.NZ:]
    p, zeta, c = z[:, 0:2], z[:, 2], z[:, 3:]
    al = a ** 2 + rhos[:, None] + 1j * g
    X, Y = xp[:, None] - b[None, :, 0], y[:, None] - b[None, :, 1]
    a0, a1 = al[None, :, 0], al[None, :, 1]
    fx, fy = -2 * a0 * X + p[None, :, 0], -2 * a1 * Y + p[None, :, 1]
    # sqrt(weight) * active * E folded in once; the factor (1/tau - i theta Delta) per direction
    E = jnp.exp(-a0 * X ** 2 + p[None, :, 0] * X + zeta[None, :] - a1 * Y ** 2 + p[None, :, 1] * Y)
    xi, eta = (xp / S)[:, None], (y / S)[:, None]
    P = c[None, :, 0] + c[None, :, 1] * eta + c[None, :, 2] * xi
    Px, Py = (c[:, 2] / S)[None, :], (c[:, 1] / S)[None, :]
    L0 = fx ** 2 + fy ** 2 - 2 * a0 - 2 * a1
    it = 1j * theta
    Es = E * (act * s[:, None])
    ti = 1 / tau
    # J_d = Es (Q / tau - i theta (Q_xx + Q_yy + 2 (Q_x fx + Q_y fy) + Q L0)) = Es (Q (1/tau - i theta L0) - i theta (Q_xx + Q_yy + 2 (Q_x fx + Q_y fy)))
    A0 = ti - it * L0
    def J(Qv, Qx, Qy, Qxx, Qyy):
        return Es * (Qv * A0 - it * (Qxx + Qyy + 2 * (Qx * fx + Qy * fy)))
    X2, Y2 = X ** 2, Y ** 2
    out = [
        J(-X2 * P, -2 * X * P - X2 * Px, -X2 * Py, -2 * P - 4 * X * Px, 0.0),
        J(-Y2 * P, -Y2 * Px, -2 * Y * P - Y2 * Py, 0.0, -2 * P - 4 * Y * Py),
        J(-fx * P, 2 * a0 * P - fx * Px, -fx * Py, 4 * a0 * Px, 0.0),
        J(-fy * P, -fy * Px, 2 * a1 * P - fy * Py, 0.0, 4 * a1 * Py),
        J(X * P, P + X * Px, X * Py, 2 * Px, 0.0),
        J(Y * P, Y * Px, P + Y * Py, 0.0, 2 * Py),
        J(P, Px, Py, 0.0, 0.0),
        Es * A0,
        Es * (eta * A0 - it * 2 * fy / S),
        Es * (xi * A0 - it * 2 * fx / S),
    ]
    Jm = jnp.stack(out, -1).reshape(xp.shape[0], K * ND)
    u = P * E
    Lu = (2 * (Px * fx + Py * fy) + P * L0) * E
    return Jm, u, Lu

@jax.jit
def volume_dirs_fused(w, w0, active, tau, nodes, weights, theta=0.5):
    rhos = jnp.array(M.RHOS)
    s = jnp.sqrt(weights)
    act = active[None, :]
    Jm, u, Lu = _fused(w.reshape(K, M.P_PACKET), rhos, nodes[0], nodes[1], None, tau, theta, act, s)
    u0, Lu0, _, _ = F._dirs(w0.reshape(K, M.P_PACKET), rhos, nodes[0], nodes[1])
    r = ((u - u0) * act).sum(1) / tau - 1j * (theta * (Lu * act).sum(1) + (1 - theta) * (Lu0 * act).sum(1))
    return Jm.real, Jm.imag, r * s

if __name__ == "__main__":
    for eps, k in ((2.0 ** -10, 6), (1.0, 7)):
        fr = pickle.load(open(G.frames_file(eps, 640), 'rb'))
        w0, act = np.asarray(fr[k][:M.N_PARAMS]), np.asarray(fr[k][M.N_PARAMS:]); w = w0 + (np.asarray(fr[k + 1][:M.N_PARAMS]) - w0) / 80
        tau = 0.4 / 640; wj, w0j, aj = jnp.array(w), jnp.array(w0), jnp.array(act)
        nodes, weights, _ = Q.build_nodes(Q.packet_data(w, act), Q.packet_data(w0, act))
        ch = list(F.chunks(nodes, weights))
        a = [np.asarray(v) for v in F.volume_dirs(wj, w0j, aj, tau, *ch[0])]
        b = [np.asarray(v) for v in volume_dirs_fused(wj, w0j, aj, tau, *ch[0])]
        Ja, Jb = a[0] + 1j * a[1], b[0] + 1j * b[1]
        print(f"eps {eps:g}: rows diff {(np.abs(Ja - Jb) / (np.abs(Ja).max(0) + 1e-300)).max():.1e}, r diff {np.abs(a[2] - b[2]).max() / np.abs(a[2]).max():.1e}")
        res = {"current": [], "fused": []}
        for rep in range(3):
            for name, f in (("current", F.volume_dirs), ("fused", volume_dirs_fused)):
                t = time.time(); jax.block_until_ready([f(wj, w0j, aj, tau, nd, wt) for nd, wt in ch]); res[name].append(time.time() - t)
        print("   " + ", ".join(f"{k} {min(v):.2f} s" for k, v in res.items()), f"({nodes.shape[1]} nodes, shared machine)")
