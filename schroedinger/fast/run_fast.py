import os
import sys
import time

# One run of the slit grid study (as qr_integrator/run_qr.py: same initial fit, freezing, error evaluation, outside
# mass by the tree quadrature) with the fast step of fast_scheme. Results: fast/results/results<tag>.jsonl.
# QR_GAMMA=value: the ||u||_Gamma^2 variant. usage: python run_fast.py eps N
os.environ.setdefault("GRID_MAX_STALL", "3")
import fast_scheme as F  # noqa: E402

Q, G, M = F.Q, F.G, F.M
sys.path.insert(0, os.path.join(os.path.dirname(F.HERE), "qr_integrator"))
import run_qr  # noqa: E402  (its setup: outside masses; folder and names are replaced below)

HERE = F.HERE
G.FOLDER = os.path.join(HERE, "results")
os.makedirs(G.FOLDER, exist_ok=True)
G.SETUP = G.SETUP + F.FAST_TAG  # run_qr has already replaced the quadrature tag by Q.QR_TAG
G.RESULTS = os.path.join(G.FOLDER, f"results{Q.QR_TAG}{F.FAST_TAG}_rho{G.RHO_GRID:g}_T{G.T_RUN:g}.jsonl")


def make_step(with_rejected=True, **kw):
    step, _ = F.make_step(with_rejected, **kw)
    state = {"n": 0, "t": time.time()}

    def logged(*args):
        out = step(*args)
        state["n"] += 1
        if state["n"] % 10 == 0:
            print(f"  [fast] step {state['n']}: {step.info['nodes']} nodes, {step.info['cells']} cells, "
                  f"{(time.time() - state['t']) / 10:.2f} s per step", flush=True)
            state["t"] = time.time()
        return out

    return logged, None


M.make_step = make_step

if __name__ == "__main__":
    print(f"fast step: {Q.QR_TAG}{F.FAST_TAG}, results {G.RESULTS}", flush=True)
    G.run(float(sys.argv[1]), int(sys.argv[2]))
