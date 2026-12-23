import json
import os
import pickle
import sys

import problem
import gauss_packets as g

# one run of the experiment: python run_one.py eps N (polynomial degree: env MINI_DEG, start time: env MINI_T0);
# frames (every 0.01 from T0) and run data to CACHE/runs/deg<DEG>[_t0<T0>]/N<N>_eps<eps>.pickle

eps, N = float(sys.argv[1]), int(sys.argv[2])
folder = problem.run_folder(g.DEG)
os.makedirs(folder, exist_ok=True)
frames, ratios, runtime = g.run(eps, N)
with open(os.path.join(folder, f"N{N}_eps{eps:g}.pickle"), "wb") as f:
    pickle.dump({"eps": eps, "N": N, "deg": g.DEG, "t0": problem.T0, "frames": frames, "gn_ratios": ratios, "runtime": runtime}, f)
print(json.dumps({"eps": eps, "N": N, "deg": g.DEG, "runtime": runtime}), flush=True)
