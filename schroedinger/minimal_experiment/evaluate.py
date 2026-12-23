import glob
import json
import os
import pickle
import sys

import numpy as np

import problem

# errors of all finished runs of degree DEG (python evaluate.py DEG): L2(Omega) errors on the grid H against the
# exact wall-free solution at t = 0.4, 0.8, 1.2 (before the walls) and, once both FD grids are cached, against the
# FD reference (problem.fd_solution) at t = 0.4, 0.8, ..., 2; -> CACHE/runs/deg<DEG>/errors.json (only new runs or
# new references are evaluated)
H = problem.FD_H
T_EXACT = (0.4, 0.8, 1.2)
T_FD = (0.4, 0.8, 1.2, 1.4, 1.6, 1.8, 2.0)

deg = int(sys.argv[1])  # start time: env MINI_T0
os.environ["MINI_DEG"] = str(deg)
import gauss_packets as g  # noqa: E402 (the degree is read at import)

t0 = problem.T0
folder = problem.run_folder(deg)
out_file = os.path.join(folder, "errors.json")
errors = json.load(open(out_file)) if os.path.exists(out_file) else {}
wall = problem.GEOMETRY == "wall"  # reference: exact_wall (ghost packet), stored under "exact" and "fd" alike
have_fd = wall or all(os.path.exists(f) for f in problem.fd_files())
if have_fd and not wall:
    gx, gy, refs, estimates = problem.fd_solution()
else:  # the grid H on FD_BOX
    x0, x1, y0, y1 = problem.FD_BOX
    gx = np.linspace(x0, x1, int(round((x1 - x0) / H)) + 1)
    gy = np.linspace(y0, y1, int(round((y1 - y0) / H)) + 1)
X, Y = np.meshgrid(gx, gy, indexing="ij")
mask = problem.inside(X, Y)
pts = np.stack([X.ravel(), Y.ravel()])
for file in sorted(glob.glob(os.path.join(folder, "N*_eps*.pickle"))):
    key = os.path.basename(file)[:-7]
    e = errors.get(key, {})
    if "exact" in e and ("fd" in e or not have_fd):
        continue
    run = pickle.load(open(file, "rb"))
    frames = run["frames"]
    n = len(frames) - 1

    def u_at(t):
        f = frames[int(round((t - t0) / g.FRAME_DT))]
        return np.where(mask, g.evaluate(f, pts).reshape(X.shape), 0) if np.all(np.isfinite(f)) else None

    def l2(u, v):
        return float("nan") if u is None else float(np.sqrt(np.sum(np.abs(u - v) ** 2)) * H)

    e.update(eps=run["eps"], N=run["N"], runtime=run["runtime"])
    if "exact" not in e:
        e["exact"] = {f"{t:g}": l2(u_at(t), np.where(mask, (problem.exact_wall if wall else problem.exact_free)(X, Y, t), 0))
                      for t in T_EXACT if t >= t0}
    if have_fd and "fd" not in e:
        e["fd"] = {f"{t:g}": l2(u_at(t), problem.reference(X, Y, t) if wall else refs[int(round(t * 10))])
                   for t in T_FD if t >= t0}
        e["fd_estimate"] = {f"{t:g}": 0.0 if wall else estimates[int(round(t * 10))] for t in T_FD if t >= t0}
    errors[key] = e
    json.dump(errors, open(out_file, "w"), indent=1)
    print(key, e["exact"], e.get("fd"), flush=True)
