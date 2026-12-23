import sys

import matplotlib.pyplot as plt
import matplotlib.tri as tri

from corner_network import DEFAULTS, reference
from manifold import *
from plots import save, style

# p of a pretrained manifold (manifold.py), of the reference and their difference at t = 0.4, 0.8, 1.2. usage: python manifold_plot.py '{"n": 16, ...}' name
if __name__ == "__main__":
    style()
    t, basis = train(json.loads(sys.argv[1])), modes(48)
    M, (domain, a, b, A), N = Manifold(t), basis, 960
    m = t["config"]["m"]
    qs = simulate(M, A[:m, :m], start_values(basis, [TEST], m)[0], N, 1e-6)[0][N // 6::N // 6]
    exact = reference(DEFAULTS, (3840,))[1][0]
    n_r, n_phi = domain.shape
    index = np.arange(n_r * n_phi).reshape(n_r, n_phi)
    k = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], -1).reshape(-1, 4)
    k = np.vstack([k[:, [0, 1, 2]], k[:, [0, 2, 3]]])
    (x, y), size = domain.x[:, k], lambda x, y: np.abs((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
    mesh = tri.Triangulation(*domain.x, k[size(x, y) > 1e-7])  # triangles without area (r = 0) are not drawn correctly
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 10))
    for i, j in enumerate((1, 3, 5)):
        p, e = np.asarray(M.z(qs[j])) @ b[:m], exact[j][:, 0]
        top = np.abs(e).max()
        for ax, v, s, title in zip(axes[i], (p, e, p - e), (top, top, 0.05 * top), (f"{M.n} parameters", "reference", "difference")):
            im = ax.tripcolor(mesh, v, cmap="RdBu_r", vmin=-s, vmax=s, shading="gouraud", rasterized=True)
            fig.colorbar(im, ax=ax, shrink=0.8)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(f"{title}, $t = {0.2 * (j + 1):.1f}$", fontsize=12)
    fig.tight_layout()
    save(fig, sys.argv[2])
