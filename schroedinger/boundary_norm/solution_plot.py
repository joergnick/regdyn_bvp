import os
import pickle
import sys

import numpy as np

import run_slit as R  # frames and folder of the runs with the boundary norm BN_ALPHA (0: L2(Gamma))

# Copy of ../qr_integrator/final_plot.py for the runs of run_slit.py, with crosses: one run as a 2x2 plot: |u_N|^2 at t = 0, 0.2, 0.4 with the packet centers (small red crosses) and the FD
# reference |u_FD|^2 at t = 0.4; each panel its own color scale, max |u_FD(t)|^2 (u_N(0.4), u_FD(0.4): the same).
# usage: BN_ALPHA=0 python solution_plot.py eps N [x0 x1 y0 y1]
G, M, jnp = R.G, R.M, R.Q.jnp
slit = G.slit
plt = slit.plt
TIMES = (0.0, 0.2, 0.4)  # frames every 0.05


def main(eps, N, window=(-6.0, 4.0, -4.0, 4.0)):
    frames = pickle.load(open(G.frames_file(eps, N), "rb"))
    gx, gy, references, _ = slit.fd_extrapolated(slit.T_END, 10)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    mask = slit.inside(X, Y)
    pts = jnp.array(np.stack([X.ravel(), Y.ravel()]))
    nan = lambda v: np.where(mask, v, np.nan)  # noqa: E731
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 16})
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
    panels = []
    for t in TIMES:
        k = int(round(t / 0.05))
        u = np.asarray(M.evaluate(frames[k], pts)).reshape(X.shape)
        panels.append((nan(np.abs(u) ** 2), rf"$|u_N|^2$, $t = {t:g}$", k, frames[k]))
    k = int(round(TIMES[-1] / 0.05))
    panels.append((nan(np.abs(references[k]) ** 2), rf"Reference, $t = {TIMES[-1]:g}$", k, None))
    for ax, (values, label, k, frame) in zip(axes.ravel(), panels):
        vmax = np.nanmax(nan(np.abs(references[k]) ** 2))  # u_N(0.4) and the reference: the same k, the same scale
        ax.set_facecolor("0.55")  # walls
        im = ax.pcolormesh(gx, gy, np.minimum(values, vmax).T, shading="auto", rasterized=True, cmap="viridis",
                           vmin=0, vmax=vmax)
        fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02, ticks=plt.MaxNLocator(6).tick_values(0, vmax))
        if frame is not None:
            W = np.asarray(frame[:M.N_PARAMS]).reshape(M.K_MAX, M.P_PACKET)
            on = np.asarray(frame[M.N_PARAMS:]) > 0
            ax.plot(W[on, 2] + M.CX, W[on, 3], "x", color="red", mew=0.8, ms=4)
        ax.set_title(label)
        ax.set_aspect("equal")
        ax.set_xlim(window[:2]), ax.set_ylim(window[2:])
    for ax in axes[-1]:
        ax.set_xlabel("$x$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$y$")
    name = os.path.join(G.FOLDER, f"final_{G.tag(eps, N)}")
    for ext in ("pdf", "png"):
        fig.savefig(f"{name}.{ext}", dpi=110, bbox_inches="tight")
    print(f"{name}.pdf")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(float(a[0]), int(a[1]), *([tuple(map(float, a[2:6]))] if len(a) >= 6 else []))
