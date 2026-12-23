import json
import os
import sys

# The slit convergence study (6 eps x 8 N) and the 2x2 solution plot with the L2(Gamma) trace norm only, in the layout
# of ../qr_integrator/results/convergence_grid92_T0.4_rho0.05_qr_tau_paper.pdf and final_*.pdf (there: H1(Gamma)).
# -> results/convergence_grid92_T0.4_rho0.05_qr_L2gamma{.png, _table.txt, _tau_paper.pdf/.png}, results/final_*galpha0*
# usage: python plot_study.py [final]        (final: also the solution plot, eps = 2^-10, N = 640)
os.environ["BN_ALPHA"] = "0"
import run_slit as R  # noqa: E402

sys.path.insert(0, os.path.dirname(R.HERE))
import convergence_slit_grid as S  # noqa: E402

EPSS = (1.0, 0.25, 0.0625, 0.015625, 0.00390625, 0.0009765625)
N_MAX = 640

if __name__ == "__main__":
    results, folder = R.G.RESULTS, R.G.FOLDER
    out = os.path.join(folder, "convergence_grid92_T0.4_rho0.05_qr_L2gamma")
    S.plot_results(results, 0.4, out, "slit, square walls, 92 Gaussians x linear polynomials on a fixed grid, GN 2, "
                   "Re alpha >= 0.05, L2(Gamma) instead of H1(Gamma)", quiet=True, epss=EPSS)
    # paper figure: only the runs N <= N_MAX
    filtered = os.path.join(folder, f"results_L2study_N{N_MAX}.jsonl")
    with open(results) as src, open(filtered, "w") as f:
        f.writelines(v for v in src if json.loads(v)["N"] <= N_MAX)
    S.plot_paper(filtered, out=out + "_tau_paper", epss=EPSS, xlim=(5.2e-4, 6.0e-2), ylim=(2.5e-2, 9.0),
                 diverged=False)  # no markers for the runs that blew up
    if "final" in sys.argv:
        import solution_plot
        solution_plot.main(2.0 ** -10, 640)
