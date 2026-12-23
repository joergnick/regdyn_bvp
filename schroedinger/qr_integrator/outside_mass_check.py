import pickle, sys
import numpy as np
import qr_scheme as Q
# ||u||^2 outside the FD box and in R^2 minus walls by the pointwise tree quadrature (finest settings) vs closed form
G, M, jnp = Q.G, Q.M, Q.jnp


def masses(frame):
    w, active = np.asarray(frame[:M.N_PARAMS]), np.asarray(frame[M.N_PARAMS:])
    nodes, weights, _ = Q.build_nodes(Q.packet_data(w, active))
    (x0, x1, y0, y1), _, _ = G.error_box()
    total = outside = 0.0
    for nd, wt in Q.chunks(nodes, weights):
        F = (Q._fields_all(jnp.array(w).reshape(M.K_MAX, M.P_PACKET), jnp.array(M.RHOS), nd[0], nd[1])[..., 0]
             * jnp.array(active)[None, :]).sum(1)
        a2 = np.asarray(jnp.abs(F) ** 2 * wt)
        x, y = np.asarray(nd[0]) + M.CX, np.asarray(nd[1])
        out = ~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
        total += a2.sum(); outside += a2[out].sum()
    return total, outside


if __name__ == "__main__":
    f = sys.argv[1]
    frames = pickle.load(open(f, "rb"))
    cf = G.outside_masses(frames)
    for k in [int(v) for v in sys.argv[2:]]:
        tot, out = masses(frames[k])
        print(f"frame {k}: ||u||^2 (quadrature) {tot:.6f}, outside box: quadrature {out:.3e}, closed form {cf[k]:.3e}", flush=True)
