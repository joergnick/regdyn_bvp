import os
import subprocess
import sys
import time

import problem

# the (N, eps) sweep: python sweep.py DEG JOBS; runs run_one.py (caffeinated) for all pairs not done yet, JOBS at a
# time, small N first; progress in CACHE/runs/deg<DEG>/sweep.log
NS = [int(n) for n in os.environ.get("MINI_NS", "200,400,800,1600,3200").split(",")]
EPS = [float(e) for e in os.environ.get("MINI_EPS", "0.001,0.003,0.01,0.03,0.1").split(",")]
HERE = os.path.dirname(os.path.abspath(__file__))

deg, jobs = int(sys.argv[1]), int(sys.argv[2])
folder = problem.run_folder(deg)  # (DELTA, T0, LAYOUT, INIT from the environment, passed on to the runs)
os.makedirs(folder, exist_ok=True)
log = open(os.path.join(folder, "sweep.log"), "a")
# pairs with a log already (finished, or still running from an earlier sweep) are skipped
todo = [(N, eps) for N in NS for eps in EPS if not os.path.exists(os.path.join(folder, f"N{N}_eps{eps:g}.log"))]
running = {}
while todo or running:
    for p in [p for p in running if p.poll() is not None]:
        N, eps, t0 = running.pop(p)
        print(f"{time.strftime('%H:%M')} done  N {N} eps {eps:g} ({time.time() - t0:.0f} s, exit {p.returncode})",
              file=log, flush=True)
    while todo and len(running) < jobs:
        N, eps = todo.pop(0)
        if os.path.exists(os.path.join(folder, f"N{N}_eps{eps:g}.log")):  # started meanwhile by another sweep
            continue
        out = open(os.path.join(folder, f"N{N}_eps{eps:g}.log"), "w")
        p = subprocess.Popen(["caffeinate", "-i", sys.executable, os.path.join(HERE, "run_one.py"), str(eps), str(N)],
                             cwd=HERE, env={**os.environ, "MINI_DEG": str(deg)}, stdout=out,
                             stderr=subprocess.STDOUT)
        running[p] = (N, eps, time.time())
        print(f"{time.strftime('%H:%M')} start N {N} eps {eps:g}", file=log, flush=True)
    time.sleep(10)
print(f"{time.strftime('%H:%M')} all done", file=log, flush=True)
