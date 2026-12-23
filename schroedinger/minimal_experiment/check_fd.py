import numpy as np

import problem

# quality of the FD reference (python check_fd.py; DELTA from the environment): against the exact wall-free solution
# (t <= 1, before the walls), the grid FD_H against 2 FD_H, and the time step DT against DT / 2 (on the grid 2 FD_H)
h = problem.FD_H
gx, gy, fine = problem.fd_reference(h, order=problem.FD_ORDER)
coarse = problem.fd_reference(2 * h, order=problem.FD_ORDER)[2]
dt = problem.DT
problem.DT = dt / 2
half = problem.fd_reference(2 * h, order=problem.FD_ORDER)[2]
problem.DT = dt
X, Y = np.meshgrid(gx, gy, indexing="ij")
mask = problem.inside(X, Y)
print(f"delta = {problem.DELTA:g}, box {problem.FD_BOX}, order {problem.FD_ORDER}, h = {h:g}, dt = {dt:g}")
print(" t   | FD_h vs exact | FD_h vs FD_2h | FD_2h(dt) vs FD_2h(dt/2) | mass in Omega (FD_h)")
for i in range(0, 21, 2):
    t = i / 10
    ex = np.where(mask, problem.exact_free(X, Y, t), 0)
    e_exact = np.sqrt(np.sum(np.abs(fine[i] - ex) ** 2)) * h if t <= 1.0 else np.nan
    e_grid = np.sqrt(np.sum(np.abs(fine[i][::2, ::2] - coarse[i]) ** 2)) * 2 * h
    e_dt = np.sqrt(np.sum(np.abs(coarse[i] - half[i]) ** 2)) * 2 * h
    print(f"{t:.1f} | {e_exact:13.2e} | {e_grid:13.2e} | {e_dt:24.2e} | {np.sum(np.abs(fine[i]) ** 2) * h * h:.5f}")
