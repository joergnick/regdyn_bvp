import glob
import json
import os
import re

import numpy as np

# fills SLIT_TABLE, VARIANT_TABLE, HP_TABLE in README.md from the results (run after summary.py / slit_boundary.py)
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def fmt(v):
    if v is None:
        return ""
    return "blow-up" if not np.isfinite(v) or v > 1e3 else f"{v:.3g}"


def load(f):
    return {(r["eps"], r["N"]): r["error"][-1] for r in map(json.loads, open(f))}


qr = load(os.path.join(HERE, "..", "qr_integrator", "results", "results_qr_p10_cg4_ck8_tail12_rho0.05_T0.4.jsonl"))
var = {re.search(r"slit_(galpha[^/]*?)_rho", f).group(1): load(f)
       for f in glob.glob(os.path.join(RES, "results_slit_galpha*.jsonl"))}
var["galpha1"] = qr
a0, a10 = var["galpha0"], var.get("galpha10", {})
rows = ["| eps | N | L2 (ALPHA = 0) | L2 + H1 (ALPHA = 1) | L2 + 10 H1 |", "|---|---|---|---|---|"]
for k in sorted(set(a0) | set(a10), key=lambda k: (-k[0], k[1])):
    rows.append(f"| 2^{np.log2(k[0]):.0f} | {k[1]} | {fmt(a0.get(k))} | {fmt(qr.get(k))} | "
                f"{fmt(a10.get(k)) if k in a10 else ''} |")
slit_table = "\n".join(rows)

names = [("galpha0", "L2"), ("galpha0.001", "L2 + 0.001 H1"), ("galpha0.1", "L2 + 0.1 H1"), ("galpha1", "L2 + H1"),
         ("galpha10", "L2 + 10 H1"), ("galpha0_gbeta0.1", "0.1 L2"), ("galpha0_gbeta17", "17 L2"),
         ("galpha1_gends0", "L2 + H1 on the faces only"), ("galpha0_gends1", "L2 + H1 on the wall ends only")]
bnd = {}
f = os.path.join(RES, "slit_variants_eps0.000976562_N80.json")
if os.path.exists(f):
    bnd = json.load(open(f))
rows = ["| trace norm | eps = 2^-6 | eps = 2^-10 | eps = 2^-10, N = 320 | ||u||_Gamma, ||d_tan u||_Gamma at T (2^-10) |",
        "|---|---|---|---|---|"]
for tag, name in names:
    v = var.get(tag, {})
    b = bnd.get(tag)
    rows.append(f"| {name} | {fmt(v.get((2.0 ** -6, 80)))} | {fmt(v.get((2.0 ** -10, 80)))} | "
                f"{fmt(v.get((2.0 ** -10, 320))) if (2.0 ** -10, 320) in v else ''} | "
                + (f"{b[0]:.3f}, {b[1]:.3f}" if b else "") + " |")
variant_table = "\n".join(rows).replace("| - |", "|  |")

rows = ["| case | N | L2 | L2 + H1 | L2 + 10 H1 | 17 L2 |", "|---|---|---|---|---|---|"]
for case in ("S0", "S2", "S4", "SN", "HN", "H4"):
    if not os.path.exists(os.path.join(RES, f"halfplane_{case}.jsonl")):
        continue
    f = os.path.join(RES, f"halfplane_{case}.jsonl")
    rs = {}
    for r in map(json.loads, open(f)):
        if r["eps"] == 2.0 ** -10:
            rs[(r["N"], r["alpha"], r["beta"])] = r["rel_error"][-1]
    for N in sorted({k[0] for k in rs}):
        if N < 40:
            continue
        rows.append(f"| {case} | {N} | " + " | ".join(fmt(rs[(N, a, b)]) if (N, a, b) in rs else ""
                                                       for a, b in ((0, 1), (1, 1), (10, 1), (0, 17))) + " |")
hp_table = "\n".join(rows)

p = os.path.join(HERE, "README.md")
s = open(p).read()
for key, table in (("SLIT_TABLE", slit_table), ("VARIANT_TABLE", variant_table), ("HP_TABLE", hp_table)):
    s = s.replace(key, table)
open(p, "w").write(s)
print(slit_table, variant_table, hp_table, sep="\n\n")
