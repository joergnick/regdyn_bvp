# Fast runs against the QR runs of qr_integrator (same eps, N, boundary variant): error at every frame, wall mass,
# runtime. usage: python compare.py
import json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
QRR = os.path.join(HERE, "..", "qr_integrator", "results")
pairs = [("original", "results_qr_p10_cg4_ck8_tail12_fast_rho0.05_T0.4.jsonl", "results_qr_p10_cg4_ck8_tail12_rho0.05_T0.4.jsonl"),
         ("||u||_Gamma^2", "results_qr_p10_cg4_ck8_tail12_gammavalue_fast_rho0.05_T0.4.jsonl",
          "results_qr_p10_cg4_ck8_tail12_gammavalue_rho0.05_T0.4.jsonl")]


def load(p):
    out = {}
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line)
            out[(r["N"], round(r["eps"], 12))] = r
    return out


def fmt(v):
    return "  blew up " if not math.isfinite(v) or v > 1e3 else f"{v:.6f}"


for name, fast, qr in pairs:
    F, Qr = load(os.path.join(HERE, "results", fast)), load(os.path.join(QRR, qr))
    for k in sorted(F):
        f, q = F[k], Qr.get(k)
        e = f"2^{round(math.log2(k[1]))}"
        print(f"{name}, eps {e}, N {k[0]}: runtime fast {f['runtime']:.0f} s, QR {q['runtime']:.0f} s "
              f"(x{q['runtime'] / f['runtime']:.1f}; QR shared the machine with 3 other runs)")
        for t, ef, eq in zip(f["t"], f["error"], q["error"]):
            rel = abs(ef / eq - 1) if math.isfinite(ef) and math.isfinite(eq) and eq else float("nan")
            print(f"   t {t:.2f}: fast {fmt(ef)}  QR {fmt(eq)}  rel. diff {rel:.1e}")
