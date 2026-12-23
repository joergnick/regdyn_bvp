import os
import sys

import jax
from jax import lax
from jax import numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from integrator import MidpointWave  # sets jax_enable_x64

# MidpointWave.step (../integrator.py) for the case that the Jacobian is renewed after every accepted update, compiled as a whole (lax.while_loop), so that
# nothing is copied to the CPU between the Gauss-Newton iterations. The algorithm and all decisions are the same:
#     (J^T J + (3/2 shift + mu) I) d = -J^T r - shift / 2 (theta - theta_n),   shift = eps^2 / tau^2,
# an update is accepted if F decreases by at least 1/10 of the predicted decrease, otherwise mu -> max(10 mu, shift). Differences:
#   - J is never stored: J^T J and J^T r are summed over `chunks` parts of the nodes, and |r + J d|^2 = |r|^2 + 2 d.(J^T r) + d.(J^T J d)
#   - a failed Cholesky factorization gives NaN in JAX and no exception: tested with isfinite
TRACE = ("F", "predicted", "quality", "mu", "event")  # of every attempt; event: 0 accepted, 1 rejected, 2 converged only for the damped problem, 3 converged, 4 Cholesky failed
ATTEMPTS, MOST = 64, 200  # stored attempts per step, and their limit


class MidpointWaveGPU(MidpointWave):
    def __init__(self, *args, chunks=4, **options):
        super().__init__(*args, **options)
        assert self.refresh >= self.gauss_steps and self.max_refresh >= self.gauss_steps, "only for a Jacobian that is renewed after every update"
        assert not self.mixed and not self.search and not self.split and not self.balance and self.defect_tol is None and self.sampler.kind != "leverage"
        assert all(n % chunks == 0 for n in self.sampler.n_keep), "the numbers of nodes must be multiples of chunks"
        self.params = jnp.asarray(self.params)
        residual, jacobian, gauss_steps = self._residual, self._jacobian, self.gauss_steps
        tol_gain, most, relax, n = self.tol_gain, self.max_rejections, self.relax, self.network.n_params
        cut = lambda a: jnp.moveaxis(a.reshape(a.shape[:-1] + (chunks, -1)), -2, 0)  # the nodes are the last axis

        def normal_equations(p, p0, points, tau):
            def add(carry, part):
                J, r = jacobian(p, *part, tau), residual(p, p0, *part, tau)
                return (carry[0] + J.T @ J, carry[1] + J.T @ r), None
            return lax.scan(add, (jnp.zeros((n, n)), jnp.zeros(n)), tuple(cut(a) for a in points))[0]

        def step(p0, mu0, points, others, tau, eps):
            shift, eye = eps ** 2 / tau ** 2, jnp.arange(n)
            r0 = residual(p0, p0, *points, tau)

            def attempt(s):
                G, b = lax.cond(s["renew"], lambda: normal_equations(s["p"], p0, points, tau), lambda: (s["G"], s["b"]))
                p, F, mu = s["p"], s["F"], s["mu"]
                L = jsl.cholesky(G.at[eye, eye].add(1.5 * shift + mu), lower=True)
                factored = jnp.all(jnp.isfinite(L))
                d = -jsl.cho_solve((L, True), b + 0.5 * shift * (p - p0))
                new = p + d
                distance = 0.5 * shift * jnp.sum((new - p0) ** 2)
                predicted = F - (s["rr"] + 2 * (d @ b) + d @ (G @ d)) - distance
                small = factored & (predicted < tol_gain * F)
                r = residual(new, p0, *points, tau)
                rr = r @ r
                F_new = rr + distance
                quality = jnp.where(jnp.isfinite(F_new), (F - F_new) / predicted, -1.0)
                accept = factored & ~small & (quality >= 0.1)
                reject = ~accept & ~small  # also for a failed factorization
                rejected = s["rejected"] + reject
                converged = small & (mu <= shift)
                failed = ~factored & (~jnp.all(jnp.isfinite(G)) | ((rejected > most) & (s["gn"] == 0)))
                stop = converged | failed | (rejected > most) | (s["attempts"] + 1 >= MOST)
                gn = s["gn"] + accept
                less = accept & (quality > 0.5) & (mu > 0) & (gn < gauss_steps)
                mu_new = jnp.where(reject, jnp.maximum(10 * mu, shift), jnp.where(small, mu / 100, jnp.where(less, jnp.where(mu > shift, mu / relax, 0.0), mu)))
                pick = lambda a, old: jnp.where(accept, a, old)
                event = jnp.where(~factored, 4.0, jnp.where(converged, 3.0, jnp.where(small, 2.0, jnp.where(accept, 0.0, 1.0))))
                k = jnp.minimum(s["attempts"], ATTEMPTS - 1)
                return dict(p=pick(new, p), rr=pick(rr, s["rr"]), inner=pick(jnp.sum(r[:n_inner] ** 2), s["inner"]), F=pick(F_new, F), mu=mu_new, G=G, b=b, renew=accept, gn=gn,
                            rejected=rejected, refreshes=s["refreshes"] + s["renew"], attempts=s["attempts"] + 1, stop=stop, failed=failed,
                            first=jnp.where(accept & jnp.isnan(s["first"]), mu, s["first"]),
                            trace=s["trace"].at[k].set(jnp.stack([F, predicted, quality, mu, event])))

            n_inner = 3 * points[0].shape[1]
            state = dict(p=p0, rr=r0 @ r0, inner=jnp.sum(r0[:n_inner] ** 2), F=r0 @ r0, mu=mu0, G=jnp.zeros((n, n)), b=jnp.zeros(n), renew=jnp.array(True), gn=jnp.array(0),
                         rejected=jnp.array(0), refreshes=jnp.array(0), attempts=jnp.array(0), stop=jnp.array(False), failed=jnp.array(False), first=jnp.array(jnp.nan),
                         trace=jnp.full((ATTEMPTS, len(TRACE)), jnp.nan))
            s = lax.while_loop(lambda s: ~s["stop"] & (s["gn"] < gauss_steps), attempt, state)
            first = jnp.where(jnp.isnan(s["first"]), 0.0, s["first"])
            info = dict(gn=s["gn"], rejected=s["rejected"], refreshes=s["refreshes"], attempts=s["attempts"], defect=jnp.sqrt(s["rr"]), start=jnp.linalg.norm(r0),
                        interior=jnp.sqrt(s["inner"]), boundary=jnp.sqrt(jnp.maximum(s["rr"] - s["inner"], 0.0)), dtheta=jnp.linalg.norm(s["p"] - p0) / tau,
                        size=jnp.linalg.norm(s["p"]), mu=s["mu"], check=jnp.linalg.norm(residual(s["p"], p0, *others, tau)), failed=s["failed"])
            return s["p"], jnp.where(first > shift, first / relax, 0.0), info, s["trace"]
        self._step = jax.jit(step)

    def nodes(self, sampler):
        (zi, wi), (zb, wb, tb) = sampler.interior(), sampler.boundary()
        return zi, wi, zb, self.beta * wb, tb

    def advance(self, tau):
        # one step; returns the information as numbers and the attempts (array); waits for the device
        new, mu, info, trace = self._step(self.params, jnp.asarray(self.mu, dtype=jnp.float64), self.nodes(self.sampler), self.nodes(self.check_sampler), tau, self.eps)
        info, trace = jax.device_get((info, trace))
        self.params, self.mu = new, mu
        return {k: float(v) for k, v in info.items()}, np.asarray(trace)
