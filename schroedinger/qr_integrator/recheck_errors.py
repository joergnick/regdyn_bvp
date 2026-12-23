import glob, json, os, pickle, sys
import numpy as np
import qr_scheme as Q
from outside_mass_check import masses
# error at t = 0.4 with the mass outside the FD box by the pointwise quadrature (closed form cancels for narrow
# packets): sqrt(box error^2 + outside mass) for all stored runs at the given eps (SVD 1e-12, 1e-9 and QR);
# results/recheck_errors.jsonl (one line per run, skipped if already there)
G, M = Q.G, Q.M
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "recheck_errors.jsonl")
CACHE = os.path.expanduser("~/.cache/regdyn_bvp")
FILES = {"1e-12": "../2d_plots/grid/results_slit_gauss_grid_T0.4_rho0.05.jsonl",
         "1e-9": "../2d_plots/grid/results_slit_gauss_grid_T0.4_rho0.05_rc1e-09.jsonl"}
FILES.update({os.path.basename(f)[8:].split("_rho")[0]: f for f in glob.glob(os.path.join(HERE, "results", "results_*.jsonl"))})
done = {(r["method"], r["eps"], r["N"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
epss = [float(v) for v in sys.argv[1:]]
for method, f in FILES.items():
    for line in open(f):
        r = json.loads(line)
        if not any(abs(r["eps"] - e) < 1e-12 for e in epss) or (method, r["eps"], r["N"]) in done:
            continue
        fr_file = os.path.join(CACHE, f"slit_gauss_grid_frames_{r['tag']}.pickle")
        if not os.path.exists(fr_file):
            continue
        frame = pickle.load(open(fr_file, "rb"))[-1]
        box = r["error_box"][-1]
        if np.all(np.isfinite(frame)) and np.isfinite(box):
            try:
                tot, out = masses(frame)
            except Exception as e:  # exploded parameters: no tree
                tot, out = float("nan"), float("nan")
        else:
            tot, out = float("nan"), float("nan")
        err = float(np.sqrt(box ** 2 + out)) if np.isfinite(out) else float("nan")
        row = dict(method=method, eps=r["eps"], N=r["N"], error_box=box, outside_quad=float(out), outside_closed=r["outside_mass"][-1],
                   norm2=float(tot), error=err, error_closed=r["error"][-1], runtime=r["runtime"])
        with open(OUT, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        done.add((method, r["eps"], r["N"]))
        print(f"{method:24s} eps {r['eps']:.6g} N {r['N']:5d}: box {box:.3e}, outside quad {out:.2e} closed {r['outside_mass'][-1]:.2e} -> error {err:.3e} (closed-form evaluation {r['error'][-1]:.3e})", flush=True)
