import glob
import json
import os
import sys

# errors of the slit runs with BN_ALPHA (boundary_norm/results) against the alpha = 1 runs of qr_integrator (QR
# solver; the fast step agrees with them to 1e-8 .. 1e-15)
HERE = os.path.dirname(os.path.abspath(__file__))
ref = {(r["eps"], r["N"]): r for r in map(json.loads, open(os.path.join(
    HERE, "..", "qr_integrator", "results", "results_qr_p10_cg4_ck8_tail12_rho0.05_T0.4.jsonl")))}
for f in sorted(glob.glob(os.path.join(HERE, "results", "results_slit_galpha*.jsonl"))):
    print(os.path.basename(f))
    print("  eps       N   | error at t = 0.1 0.2 0.3 0.4 (this)        | alpha = 1 (QR)                      | ratio at T")
    for r in sorted(map(json.loads, open(f)), key=lambda r: (-r["eps"], r["N"])):
        q = ref.get((r["eps"], r["N"]))
        e = [r["error"][i] for i in (2, 4, 6, 8)]
        eq = [q["error"][i] for i in (2, 4, 6, 8)] if q else [float("nan")] * 4
        print(f"  {r['eps']:<9.4g} {r['N']:<4d}| " + " ".join(f"{v:8.3g}" for v in e) + "  | "
              + " ".join(f"{v:8.3g}" for v in eq) + f"  | {e[-1] / eq[-1]:6.3f}")
