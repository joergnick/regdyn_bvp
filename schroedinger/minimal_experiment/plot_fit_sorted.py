import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np

import problem
import gauss_packets as g

# the amplitudes of the packets of fits of fit_initial.py sorted by absolute value (python plot_fit_sorted.py NAME ...):
# per packet |exp(zeta) c_jk| of its polynomial coefficients (left: the largest per packet; right: all coefficients),
# log scale -> plots/fit_sorted_amplitudes.png
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name in sys.argv[1:]:
    data = pickle.load(open(os.path.join(problem.CACHE, name + ".pickle"), "rb"))
    W = np.asarray(data["iterates"][-1]).reshape(-1, g.P_PACKET)
    z = W[:, g.N_REAL:g.N_REAL + g.NZ] + 1j * W[:, g.N_REAL + g.NZ:]
    coef = np.abs(np.exp(z[:, 2:3]) * z[:, 3:])  # |exp(zeta) c_jk|
    label = f"{name} (iterate {len(data['iterates']) - 1}, error {data['errors'][-1]:.1e})"
    axes[0].semilogy(np.sort(coef.max(axis=1))[::-1], "o-", ms=3, label=label)
    axes[1].semilogy(np.sort(coef.ravel())[::-1], ".-", ms=3, label=label)
axes[0].set_title(r"per packet: $\max_k |e^{\zeta_j} c_{jk}|$, sorted", fontsize=10)
axes[1].set_title(r"all coefficients $|e^{\zeta_j} c_{jk}|$, sorted", fontsize=10)
for ax, xl in zip(axes, ("packet (sorted)", "coefficient (sorted)")):
    ax.axhline(np.abs(np.exp(-0.5 * np.log(np.pi * problem.SIGMA_X * problem.SIGMA_Y))), color="0.5", ls="--", lw=0.8)
    ax.set_xlabel(xl); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
fig.suptitle(r"amplitudes of the fitted packets (dashed: the amplitude of $u_0$ itself at $t = 0$, $\|u_0\| = 1$)")
fig.tight_layout()
fig.savefig("plots/fit_sorted_amplitudes.png", dpi=90, bbox_inches="tight")
print("plots/fit_sorted_amplitudes.png")
