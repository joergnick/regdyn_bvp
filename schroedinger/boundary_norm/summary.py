import json
import os

import numpy as np

# Markdown tables of all results (slit: errors at T for alpha = 0, 1, 10 and the boundary norms; half-plane: per case
# the relative L2 error and the boundary errors at T for every trace norm) -> results/summary.md
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def fmt(v):
    return "blow-up" if not np.isfinite(v) or v > 1e3 else f"{v:.3g}"


def slit():
    ref = {(r["eps"], r["N"]): r for r in map(json.loads, open(os.path.join(
        HERE, "..", "qr_integrator", "results", "results_qr_p10_cg4_ck8_tail12_rho0.05_T0.4.jsonl")))}
    runs = {1.0: ref}
    for a in (0.0, 10.0):
        f = os.path.join(RES, f"results_slit_galpha{a:g}_rho0.05_T0.4.jsonl")
        if os.path.exists(f):
            runs[a] = {(r["eps"], r["N"]): r for r in map(json.loads, open(f))}
    keys = sorted(set(runs[0.0]) | set(runs.get(10.0, {})), key=lambda k: (-k[0], k[1]))
    bnd = json.load(open(os.path.join(RES, "slit_boundary.json"))) if os.path.exists(
        os.path.join(RES, "slit_boundary.json")) else {}
    out = ["| eps | N | error at T: alpha = 0 | alpha = 1 | alpha = 10 | error at t = 0.2 (0 / 1) |"
           " ||u||_Gamma at T (0 / 1) | ||d_tan u||_Gamma at T (0 / 1) |", "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        e = [runs[a][k]["error"][-1] if a in runs and k in runs[a] else float("nan") for a in (0.0, 1.0, 10.0)]
        mid = [runs[a][k]["error"][4] if a in runs and k in runs[a] else float("nan") for a in (0.0, 1.0)]
        b0, b1 = bnd.get(f"0_{k[0]}_{k[1]}"), bnd.get(f"1_{k[0]}_{k[1]}")
        bl = f"{fmt(b0[-1][0])} / {fmt(b1[-1][0])}" if b0 and b1 else ""
        bh = f"{fmt(b0[-1][1])} / {fmt(b1[-1][1])}" if b0 and b1 else ""
        out.append(f"| 2^{np.log2(k[0]):.0f} | {k[1]} | {fmt(e[0])} | {fmt(e[1])} | "
                   f"{fmt(e[2]) if np.isfinite(e[2]) or k in runs.get(10.0, {}) else ''} | "
                   f"{fmt(mid[0])} / {fmt(mid[1])} | {bl} | {bh} |")
    return "\n".join(out)


def halfplane(case):
    f = os.path.join(RES, f"halfplane_{case}.jsonl")
    if not os.path.exists(f):
        return ""
    rs = {}
    for r in map(json.loads, open(f)):
        rs[(r["eps"], r["N"], r["alpha"], r["beta"])] = r
    norms = sorted({(k[2], k[3]) for k in rs})
    head = " | ".join(("L2" if b == 1 else f"{b:g} L2") + ("" if a == 0 else f" + {a:g} H1") for a, b in norms)
    out = [f"| eps | N | rel. L2 error at T: {head} | ||u||_Gamma at T (same order) | ||d_y u||_Gamma at T |",
           "|---|---|---|---|---|"]
    for eps, N in sorted({(k[0], k[1]) for k in rs}, key=lambda v: (-v[0], v[1])):
        row = [rs.get((eps, N, a, b)) for a, b in norms]
        v = lambda key: " / ".join(fmt(r[key][-1]) if r else "-" for r in row)  # noqa: E731
        out.append(f"| 2^{np.log2(eps):.0f} | {N} | {v('rel_error')} | {v('gamma_l2')} | {v('gamma_h1')} |")
    return "\n".join(out)


if __name__ == "__main__":
    text = ["## Slit (T = 0.4)", "", slit(), ""]
    for case in ("S0", "S2", "S4", "SN", "HN", "H4"):
        t = halfplane(case)
        if t:
            text += [f"## Half-plane {case}", "", t, ""]
    open(os.path.join(RES, "summary.md"), "w").write("\n".join(text))
    print("\n".join(text))
