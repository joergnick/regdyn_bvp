import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np

import problem
import gauss_packets as g

# all parameters of fits of fit_initial.py (the real parameter vectors of the Gauss-Newton fit) in absolute value,
# sorted, in one plot (python plot_fit_all_params.py NAME ...); the first fit colored by the parameter type
# -> plots/fit_all_parameters_sorted.png
types = (["a"] * 2 + ["b"] * 2 + ["g (chirp)"] * 2 + ["p"] * 2 + ["zeta"] + ["c"] * g.NB) * 2  # Re, then Im of p, zeta, c
types = types[:g.N_REAL] + [f"{t}" for t in types[g.N_REAL:g.N_REAL + g.NZ]] + [f"{t}" for t in types[g.N_REAL:g.N_REAL + g.NZ]]
fig, ax = plt.subplots(figsize=(10, 5))
for i, name in enumerate(sys.argv[1:]):
    data = pickle.load(open(os.path.join(problem.CACHE, name + ".pickle"), "rb"))
    W = np.asarray(data["iterates"][-1]).reshape(-1, g.P_PACKET)
    v = np.abs(W).ravel()
    order = np.argsort(v)[::-1]
    label = f"{name} (iterate {len(data['iterates']) - 1}, error {data['errors'][-1]:.1e})"
    if i == 0:
        kind = np.tile(np.array(types), W.shape[0])[order]
        for t, color in zip(["a", "b", "g (chirp)", "p", "zeta", "c"], ["C0", "C1", "C2", "C3", "C4", "k"]):
            sel = kind == t
            ax.semilogy(np.flatnonzero(sel), v[order][sel], "o", ms=2.5, color=color, label=f"{t} ({label.split(' (')[0]})")
    else:
        ax.semilogy(v[order], "-", color="0.5", lw=1.2, label=label)
ax.set_xlabel("parameter (sorted by absolute value)"); ax.set_ylabel("|parameter|")
ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
ax.set_title("all real parameters of the fits (a, b, g real; p, zeta, c: Re and Im), absolute values sorted", fontsize=10)
fig.tight_layout()
fig.savefig("plots/fit_all_parameters_sorted.png", dpi=90, bbox_inches="tight")
print("plots/fit_all_parameters_sorted.png")
