import os, sys, pickle
import numpy as np
import fast_scheme as F
Q, G, M = F.Q, F.G, F.M
import run_qr  # noqa: F401
eps, N, k = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
fr = pickle.load(open(G.frames_file(eps, N), "rb"))[k]
w, act = np.asarray(fr[:M.N_PARAMS]), np.asarray(fr[M.N_PARAMS:])
nodes, weights, cells = Q.build_nodes(Q.packet_data(w, act))
p2 = Q.QR_NODES ** 2
L = nodes.reshape(2, -1, p2)
lo, hi = L.min(2), L.max(2)  # leaf boxes (2, leaves)
W = w.reshape(M.K_MAX, M.P_PACKET)
a, b, p = W[:, 0:2], W[:, 2:4], W[:, 6:8]
re_al = a ** 2 + M.RHOS[:, None]
center = b + p / (2 * re_al)
ctr = 0.5 * (lo + hi)
def morton(x, y, bits=16):
    xi = ((x - x.min()) / (np.ptp(x) + 1e-12) * (2 ** bits - 1)).astype(np.int64)
    yi = ((y - y.min()) / (np.ptp(y) + 1e-12) * (2 ** bits - 1)).astype(np.int64)
    code = np.zeros_like(xi)
    for i in range(bits):
        code |= ((xi >> i) & 1) << (2 * i) | ((yi >> i) & 1) << (2 * i + 1)
    return code
for tail in (30, 40):
    radius = np.sqrt(tail / re_al)
    for order_name, order in (("tree", np.arange(lo.shape[1])), ("morton", np.argsort(morton(ctr[0], ctr[1])))):
        for per in (20, 41, 82):  # leaves per chunk (x100 nodes)
            fr_k, cost_g, cost_d = [], 0, 0
            for i in range(0, len(order), per):
                ids = order[i:i + per]
                x0, x1, y0, y1 = lo[0, ids].min(), hi[0, ids].max(), lo[1, ids].min(), hi[1, ids].max()
                dx = np.maximum(0, np.maximum(x0 - center[:, 0], center[:, 0] - x1)) / radius[:, 0]
                dy = np.maximum(0, np.maximum(y0 - center[:, 1], center[:, 1] - y1)) / radius[:, 1]
                kc = int(((dx ** 2 + dy ** 2 <= 1) & (act > 0)).sum())
                fr_k.append(kc); cost_g += len(ids) * kc ** 2; cost_d += len(ids) * kc
            n = lo.shape[1]
            print(f"tail {tail} {order_name:6} {per * 100:5d} nodes/chunk: packets per chunk mean {np.mean(fr_k):.1f} max {max(fr_k)}, "
                  f"Gram cost {cost_g / (n * 92 ** 2):.2f}, directions cost {cost_d / (n * 92):.2f} of dense")
