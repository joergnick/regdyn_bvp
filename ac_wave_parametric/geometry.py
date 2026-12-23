import numpy as np
from jax import numpy as jnp

# Domains Omega in R^2 that are strips around a centre line: x = gamma(s) + r n(s), 0 <= s <= L, |r| <= w, where the
# centre line gamma consists of straight segments and circular arcs (piecewise constant curvature kappa). With the
# normal n = (-sin(phi), cos(phi)) of the direction angle phi (phi' = kappa), the map has the orthogonal metric
#     dx = h ds dr,   h(s, r) = 1 - kappa(s) r,
# so quadrature and the reference solver work on the rectangle (0, L) x (-w, w). The network only ever sees x.


class Strip:
    def __init__(self, segments, w, start=(0.0, 0.0), angle=0.0, name="strip"):
        # segments: [(length, curvature), ...]
        self.segments, self.w, self.name = segments, w, name
        self.breaks = np.cumsum([0.0] + [l for l, _ in segments])
        self.kappas = np.array([k for _, k in segments], dtype=float)
        self.length = self.breaks[-1]
        # start point and direction angle of every segment
        points, angles = [np.array(start, dtype=float)], [angle]
        for l, k in segments:
            q, _ = self._segment(points[-1], angles[-1], k, l)
            points.append(q)
            angles.append(angles[-1] + k * l)
        self.points, self.angles = np.array(points[:-1]), np.array(angles[:-1])
        self.area = 2 * w * self.length  # the part -kappa r of h integrates to 0

    @staticmethod
    def _segment(p, phi, k, l):
        if k == 0:
            return p + l * np.array([np.cos(phi), np.sin(phi)]), phi
        phi1 = phi + k * l
        return p + np.array([np.sin(phi1) - np.sin(phi), np.cos(phi) - np.cos(phi1)]) / k, phi1

    def frame(self, s):
        # centre line point (2, M), direction angle and curvature at s (M,), jax
        i = jnp.clip(jnp.searchsorted(jnp.array(self.breaks), s, side="right") - 1, 0, len(self.kappas) - 1)
        k, phi0, l = jnp.array(self.kappas)[i], jnp.array(self.angles)[i], s - jnp.array(self.breaks)[i]
        p0 = jnp.array(self.points)[i].T
        phi = phi0 + k * l
        # (sin(phi) - sin(phi0)) / k = l sinc(k l / 2) cos((phi + phi0) / 2), also valid for k = 0
        mid, chord = phi0 + k * l / 2, l * jnp.sinc(k * l / 2 / jnp.pi)
        return p0 + chord * jnp.stack([jnp.cos(mid), jnp.sin(mid)]), phi, k

    def map(self, s, r):
        # x (2, M), metric h (M,), unit tangent e_s (2, M), unit normal e_r (2, M)
        p, phi, k = self.frame(s)
        e_s, e_r = jnp.stack([jnp.cos(phi), jnp.sin(phi)]), jnp.stack([-jnp.sin(phi), jnp.cos(phi)])
        return p + r * e_r, 1 - k * r, e_s, e_r

    def outline(self, n=400):
        s = np.linspace(0, self.length, n)
        a = np.asarray(self.map(jnp.array(s), jnp.full(n, self.w))[0])
        b = np.asarray(self.map(jnp.array(s), jnp.full(n, -self.w))[0])
        return np.concatenate([a, b[:, ::-1], a[:, :1]], axis=1)


def square(side=2.0):
    # (-side/2, side/2)^2
    return Strip([(side, 0.0)], side / 2, start=(-side / 2, 0.0), name="square")


def horseshoe(leg=1.0, radius=0.8, w=0.35, opening=np.pi):
    # two legs of the given length joined by an arc of centre line radius `radius` and angle `opening`; the legs point
    # downwards for opening = pi (a "U" turned upside down), and towards each other for opening > pi
    phi0 = np.pi / 2 + (opening - np.pi) / 2
    bend = radius * opening
    d = Strip([(leg, 0.0), (bend, -1 / radius), (leg, 0.0)], w, angle=phi0, name="horseshoe")
    # centre of the arc at the origin
    c = d.points[1] + radius * np.array([np.sin(phi0), -np.cos(phi0)])
    return Strip(d.segments, w, start=-c, angle=phi0, name="horseshoe")


# ---------------------------------------------------------------------------------------------------------------------
# Wave speed c(x; a) = c_0(x) + a_max sum_j a_j chi_j(x), a in [-1, 1]^m, chi_j = exp(-|x - x_j|^2 / (2 width^2))


class WaveSpeed:
    def __init__(self, c0=None, centers=(), width=0.3, a_max=0.2):
        self.c0 = c0 if c0 is not None else (lambda x: jnp.ones(x.shape[1]))
        self.centers = np.asarray(centers, dtype=float).reshape(-1, 2)
        self.m, self.width, self.a_max = len(self.centers), width, a_max

    def __call__(self, x, a):
        # x (2, M), a (m, M)
        c = self.c0(x)
        if self.m == 0:
            return c
        d2 = jnp.sum((x[None] - jnp.array(self.centers)[:, :, None]) ** 2, axis=1)
        return c + self.a_max * jnp.sum(a * jnp.exp(-d2 / (2 * self.width ** 2)), axis=0)


def centers_along(domain, m, margin=0.0):
    # m points on the centre line, equally spaced on [margin, L - margin] (midpoints of m cells)
    s = margin + (domain.length - 2 * margin) * (np.arange(m) + 0.5) / max(m, 1)
    return np.asarray(domain.map(jnp.array(s), jnp.zeros(m))[0]).T
