import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Slit: (left) error over time at eps = 2^-10, N = 80 for every trace-norm variant; (middle) error at T against N for
# alpha = 0, 1, 10 (one color per eps); (right) ||u||_Gamma and ||d_tan u||_Gamma over time for alpha = 0, 1
# (eps = 2^-10, N = 80; from slit_boundary.json). -> results/slit_trace_norm.png / .pdf
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
QR = os.path.join(HERE, "..", "qr_integrator", "results", "results_qr_p10_cg4_ck8_tail12_rho0.05_T0.4.jsonl")


def label(tag):
    # galpha<a>[_gbeta<b>][_gends<e>] -> readable
    import re
    v = dict(re.findall(r"g(alpha|beta|ends)([0-9.e-]+)", tag))
    a, b, e = v.get("alpha", "1"), v.get("beta", "1"), v.get("ends")
    s = ("L2" if b == "1" else f"{b} L2") + ("" if a == "0" else f" + {a} H1")
    return s + (f" (ends: {e} H1)" if e is not None else "")


def runs():
    out = {"L2 + 1 H1": {(r["eps"], r["N"]): r for r in map(json.loads, open(QR))}}
    for f in glob.glob(os.path.join(RES, "results_slit_galpha*.jsonl")):
        tag = os.path.basename(f)[len("results_slit_"):].split("_rho")[0]
        out[label(tag)] = {(r["eps"], r["N"]): r for r in map(json.loads, open(f))}
    return out


def main():
    R = runs()
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    key = (2.0 ** -10, 80)
    for name in sorted(R, key=lambda n: (n != "L2", n)):
        r = R[name].get(key)
        if r:
            axs[0].semilogy(r["t"], r["error"], "o-", ms=3, lw=2.5 if name in ("L2", "L2 + 1 H1") else 1,
                            label=f"{name}: {r['error'][-1]:.3f}")
    axs[0].set(title="slit, eps = 2^-10, N = 80: error over time", xlabel="t", ylabel="L2 error")
    axs[0].legend(fontsize=7)
    colors = {1.0: "C0", 2.0 ** -6: "C1", 2.0 ** -10: "C2"}
    for name, ls in (("L2", "-"), ("L2 + 1 H1", "--"), ("L2 + 10 H1", ":")):
        for eps, c in colors.items():
            sel = sorted((k[1], v["error"][-1]) for k, v in R.get(name, {}).items() if k[0] == eps)
            sel = [(n, e) for n, e in sel if np.isfinite(e) and e < 10]
            if sel:
                axs[1].loglog(*zip(*sel), ls, marker="o", ms=4, color=c, label=f"eps {eps:g}, {name}")
    axs[1].set(title="error at T = 0.4 (blow-ups omitted)", xlabel="N")
    axs[1].legend(fontsize=7)
    bfile = os.path.join(RES, "slit_boundary.json")
    if os.path.exists(bfile):
        B = json.load(open(bfile))
        t = np.linspace(0, 0.4, 9)
        for a, ls in (("0", "-"), ("1", "--")):
            v = B.get(f"{a}_{key[0]}_{key[1]}")
            if v:
                v = np.array(v)
                axs[2].semilogy(t, v[:, 0], ls, color="C0", label=f"||u||_Gamma, alpha {a}")
                axs[2].semilogy(t, v[:, 1], ls, color="C3", label=f"||d_tan u||_Gamma, alpha {a}")
        axs[2].set(title="boundary error, eps = 2^-10, N = 80", xlabel="t")
        axs[2].legend(fontsize=7)
    for ax in axs:
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(RES, f"slit_trace_norm.{ext}"), dpi=130)


if __name__ == "__main__":
    main()
