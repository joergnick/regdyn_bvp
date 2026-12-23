# Plan for the night of 22 December 2026

One experiment for both goals: semilinear acoustic wave equation c^-2 d_t p + div v = g(p), d_t v + grad p = 0, p = 0 on
Gamma, on the 270 degree sector, pulse running into the corner, c = 1 + a_max sum_j a_j chi_j(x) with many defect bumps
a in [-1, 1]^m (`semilinear.py`). The same runs with L2(Gamma) and with H1(Gamma).

1. Faster solver: importance sampling, at most 2 Jacobians per step, mixed precision only if the defect stays the same.
2. Reference solution (sector, semilinear, variable c), checked against itself and the linear code.
3. Pilot runs: m, a_max, width; target: worst error over a below 5 %, and well below the effect of a and of g.
4. L2(Gamma) against H1(Gamma): same settings, tau study, several seeds of nodes; boundary defect and error from it.
5. Figures, README, report.

Status 02:10: a smooth network cannot represent grad p, v ~ r^(-1/3) at the corner; half of the squared defect was at r < 0.01.
Singular functions in the output layer (`corner_terms`) reduce the defect by a factor of 7, output weights affine in a
(`modulated`) help the fit. Then: H1/L2 pair with m = 8; if the worst error is 1-5 %: more bumps (m = 16, 24), seeds, tau study.

Status 02:45: main study `results/semilinear.jsonl` (m = 16, a_max = 0.025, both norms, N = 50, 100, 200, seeds), and
`results/semilinear_norms.jsonl` (m = 0, both norms, with and without corner functions, seeds 0-2, N = 240, 480), because with corner
functions L2(Gamma) was not worse than H1(Gamma) in the pilot (m = 8). Then: figures, README, report.

Status 03:55: m = 16, a_max = 0.025, H1(Gamma): 4.5 % for random a, 16.5 % for a = (1, ..., 1). Final problem: a_max = 0.015, a quarter of
the nodes with aligned a (`aligned`), test also at 8 random corners of the parameter domain (`vertices`). Queue: N = 200, 100, 50, second seed.

Status 04:05: norm study changed: also width 32 (the size of the earlier linear study, where H1(Gamma) won), seeds 1, 2 only with N = 240.

Status 06:10: figures `semilinear_solution`, `semilinear_study`, `semilinear_norms` ready, README has files and options; open: results in the README, redraw the figures when the queues are finished, report.

Status 07:05: after the main study a third seed of width 32 (smooth, corner functions; both norms) is computed, log `results/logs/semilinear_norms_seed2.log`.

Status 08:06: decision of the user: no singular corner functions, only parametrizations that do not know the domain. All further runs with `corner_terms` = 0: 16 bumps with N = 100, 200, 50 and a second seed (log `semilinear_plain.log`), width 32 without bumps, seeds 1 and 2.

Status 08:50: plain network, 16 bumps, N = 100: worst error H1(Gamma) 8.6 %, L2(Gamma) 7.0 % (rms 4.6 / 5.2 %; boundary values alone, a = 0: 0.7 / 4.2 %). Target missed: next eps = 3e-5, then width 40, then second seed, N = 200, 50.

Status 09:14: eps = 3e-5 is worse (H1(Gamma), worst error 10.1 % instead of 8.6 %, already 5.1 % at t = 0.2); the L2(Gamma) run with it was stopped at step 10. Now width 40.

Status 09:38: new solver option `split` (integrator.py; a step that did not converge is repeated as two half steps), in test; H1(Gamma) runs have single steps with a defect 3-10 times too large. split = 3 with factor 2 was too expensive (> 23 min for 20 steps).

Status 09:52: split = 1 (trigger: 3 x median defect of the last 5 steps) works: mean defect of the first 20 steps 0.046 instead of 0.106, 2.4 x the time there. All further runs with split = 1, N = 100: width 40 (both norms), width 32 (H1(Gamma) seeds 0, 1; L2(Gamma) seed 1; for L2(Gamma) seed 0 split would never have been used, the old run counts).

Status 10:01: study without bumps complete (plain network, 3 seeds; width 32: L2(Gamma) 7.7-7.9 %, H1(Gamma) 2.9-4.5 %).

Status 10:30: 16 bumps, width 32, H1(Gamma) with split: worst 7.6 %, random 4.2 %, rms 4.2 %. If width 40 is also above 5 %: a_max = 0.01 (reference solutions are being computed).

Status 10:45: width 40, H1(Gamma), split: worst 6.6 % (all bumps +1), random 3.9 %, corners 4.9 %, rms 3.7 %. Next: a_max = 0.01, width 40, both norms (log `semilinear_weak.log`).

Status 12:42: width 40, L2(Gamma): worst 9.0 %, rms 6.4 % (width 32: 7.0 / 5.2 %), boundary values alone 5.6 % (a = 0). H1(Gamma) improves with the width, L2(Gamma) does not.

Status 13:26: a_max = 0.01, width 40, H1(Gamma), N = 100: worst 5.13 % (all bumps +1), all other a at most 4.04 %, rms 3.1 %. Running: L2(Gamma), and H1(Gamma) with N = 200 (log `semilinear_weak_N200.log`).

Status 13:41: H1(Gamma) N = 200 paused (SIGSTOP) until the L2(Gamma) run is finished, because of swapping; its run time includes the pause.

Status 14:18: the user wants a real convergence plot: error over tau for the semilinear equation without bumps, plain network, width 32, both norms, eps = 1e-4 only (no eps study), N = 30 to 480 (`results/semilinear_convergence.jsonl`, log `semilinear_convergence.log`, figure `plots/semilinear_convergence`).

Status 23 December 00:55: the user wants two strong bumps instead: m = 2, a_max = 0.2, error over tau (N = 25 to 400) for eps = 1e-3 to 1e-6, both norms, at most 10 iterations per step (`results/semilinear_m2.jsonl`, logs `semilinear_m2_a*.log`, figure `plots/semilinear_m2_convergence`). Stopped: 16 bumps with N = 200, tau study without bumps.

Status 01:40: with small eps steps ended with a defect up to 100 times too large (both Jacobians used, two rejections). New option `persist` (more damping instead of ending the step, still 2 Jacobians). A third Jacobian in such steps (max_refresh = 3) is clearly better, but the user's limit is 2: asked. The study starts again with persist in `results/semilinear_m2_persist.jsonl`; `semilinear_m2.jsonl` holds the 6 runs before.

Status 04:40: L2(Gamma), eps = 1e-6, N = 200 stopped with NaN at step 83: the Cholesky safeguard gave up on a step that already had accepted updates. Corrected in integrator.py (last accepted iterate is kept), other results bitwise identical; the run was repeated and is complete.

Status 06:05: all L2(Gamma) runs of the two-bump study finished; the last two H1(Gamma) runs (N = 400, eps = 1e-5 and 1e-6) run in parallel.

Status 06:47: two-bump study complete (40 of 40 points), plot `plots/semilinear_m2_convergence`, table in README.md. No runs left. Open: third Jacobian for eps <= 1e-5, wider network.

Status 23 December, later: the user wants the convergence plot at the corner without bumps for the semilinear equation: `results/semilinear_corner_convergence.jsonl`, logs `semilinear_corner_a*.log`, figure `plots/semilinear_corner_convergence` (eps = 1e-3, 1e-4, 1e-5, N = 30 to 480, both norms, `persist`).

Status 23 December, 11:05: runs semilinear_corner_convergence stopped on request (7 runs stored), packets (packets.py, analytic.py, architectures.py, architecture_study.py) stopped after K = 92 (both norms) and K = 153 (L2(Gamma)), N = 240. New question of the user: corner_convergence_gn5 with smaller networks (deep and narrow, ...), and which effort (GN iterations, Jacobians, nodes, parameters) can be reduced without loss of accuracy: `effort.py`, `results/effort.jsonl`, logs `effort_*.log`. Screening with N = 120, eps = 1e-4, three seeds; compared is the error without the time step (error_projection), which hardly depends on tau for the width 32.

23 December, 14:00 to 16:05: few parameters (README, figure plots/few_parameters): POD, eigenfunctions, manifolds (Muon: n = 8 0.7 %, n = 16 0.6 % total, N = 960). small.py stopped after two runs. Both convergence_grid plots complete.
