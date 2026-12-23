import json
import sys

import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np
from jax import numpy as jnp

from architectures import Packets
from corner_network import DEFAULTS, problem, reference
from plots import save, style

# p of the packets (results of packets_sampled.py) for L2(Gamma) and H1(Gamma), the reference and the differences. The error of v = (v_1, v_2) near the corner is
# drawn as well (|v - reference|). usage: python packets_plot.py w name [across]
if __name__ == "__main__":
    style()
    runs, across = {}, float(sys.argv[3]) if len(sys.argv) > 3 else None
    config = {**DEFAULTS, "across": across}
    for line in open("results/packets_sampled.jsonl"):
        r = json.loads(line)
        if r["config"].get("w") == float(sys.argv[1]) and r["config"].get("across") == across:
            runs[r["config"]["alpha"]] = r
    domain, (exact,) = reference(config, (3840,))
    x, columns = jnp.array(domain.x), (0, 2, 3, 4, 6)
    first = np.array(problem(config)[2](x))
    first[domain.B, 0] = 0
    fields = [first] + list(exact)
    true = [e[:, 0] for e in fields]
    n_r, n_phi = domain.shape
    index = np.arange(n_r * n_phi).reshape(n_r, n_phi)
    k = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], -1).reshape(-1, 4)
    k = np.vstack([k[:, [0, 1, 2]], k[:, [0, 2, 3]]])
    a, b = domain.x[:, k]
    mesh = tri.Triangulation(*domain.x, k[np.abs((a[:, 1] - a[:, 0]) * (b[:, 2] - b[:, 0]) - (a[:, 2] - a[:, 0]) * (b[:, 1] - b[:, 0])) > 1e-7])
    rows = [("reference", true, 1.0)]
    for alpha, r in sorted(runs.items()):
        name, net = (r"$L^2(\Gamma)$", r"$H^1(\Gamma)$")[alpha], Packets(r["n_params"] // 22, "poly", axis=True)
        u = [np.asarray(net.values(jnp.array(q), x)[0]) for q in r["params"]]
        p = [q[:, 0] for q in u]
        rows += [(name, p, 1.0), (name + " difference", [a - b for a, b in zip(p, true)], 0.2), (name + " error of $v$", [np.hypot(*(a - b)[:, 1:].T) for a, b in zip(u, fields)], None)]
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(2.9 * len(columns) + 0.8, 2.75 * len(rows)), layout="constrained")
    for i, (name, p, scale) in enumerate(rows):
        for ax, j in zip(axes[i], columns):
            if scale:
                top = scale * np.abs(true[j]).max()
                ax.tripcolor(mesh, p[j], cmap="RdBu_r", vmin=-top, vmax=top, shading="gouraud", rasterized=True)
            else:
                ax.tripcolor(mesh, p[j], cmap="Reds", vmin=0, vmax=0.2 * np.abs(true[j]).max(), shading="gouraud", rasterized=True)
                ax.set_xlim(-0.3, 0.3)
                ax.set_ylim(-0.3, 0.3)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(f"$t = {0.2 * j:.1f}$")
        axes[i, 0].set_ylabel(name + ("" if scale == 1 else "\n(colours 5 x finer)" if scale else "\nnear the corner"))
    n = next(iter(runs.values()))["n_params"]
    fig.suptitle(f"Pressure $p$, {n // 22} Gaussian packets ({n} parameters), sampled nodes")
    save(fig, sys.argv[2])
