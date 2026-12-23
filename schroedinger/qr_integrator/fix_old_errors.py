import json
import os
import pickle
import shutil
import sys

import numpy as np

# The QR runs made before run_qr.py computed the outside-box mass by quadrature (closed form: cancels for narrow
# packets -> NaN or wrong errors): recompute outside_mass at all frames by the tree quadrature and the error as
# sqrt(error_box^2 + outside) (G.full_errors), in place; backup <file>.bak. Lines with "outside_quadrature": true
# are left alone; lines appended while it runs are kept unchanged.
# usage: python fix_old_errors.py results/results_*.jsonl
import run_qr as R  # noqa: E402

G = R.G

for path in sys.argv[1:]:
    shutil.copy(path, path + ".bak")
    lines = [json.loads(v) for v in open(path)]
    for r in lines:
        if r.get("outside_quadrature"):
            continue
        frames = pickle.load(open(os.path.join(G.slit.CACHE, f"slit_gauss_grid_frames_{r['tag']}.pickle"), "rb"))
        out = R.outside_masses(frames)
        old = r["error"][-1]
        r["outside_mass_closed_form"] = r["outside_mass"]
        r["outside_mass"] = out
        r["error"] = G.full_errors(r["error_box"], out)
        r["outside_quadrature"] = True
        print(f"{path}: eps {r['eps']:g} N {r['N']}: error at t = {r['t'][-1]:g}: {old:.4e} -> {r['error'][-1]:.4e}",
              flush=True)
    # runs that finished meanwhile (appended by the running queues) are kept as they are
    new = open(path).readlines()[len(lines):]
    with open(path, "w") as f:
        f.writelines([json.dumps(r) + "\n" for r in lines] + new)
