"""Independent floating forward minimization on the projected demand polygon.

Uses the V2 polygon/edge-root primitives. The certified solver checks witnesses
using exact rational variational inequalities.
"""
from itertools import product

import numpy as np
from scipy.optimize import brentq

from .queueing import stable_box

FLOW_TOL = 1e-6


def erlang(load, k, nu):
    """Waiting, service and delay probability in service-day units."""
    capacity = k * nu
    if load >= capacity or load < -1e-8:
        raise ValueError(f"Unstable load {load} for capacity {capacity}")
    offered = max(0.0, load) / nu
    term = total = 1.0
    for n in range(1, k):
        term *= offered / n
        total += term
    tail = term * (offered / k) * capacity / (capacity - load)
    pw = tail / (total + tail)
    return pw / (capacity - load), 1.0 / nu, pw


def queue_values(M, k, loads):
    entries = np.array([erlang(loads[j], k[j], float(M.nu[j])) for j in range(2)])
    wait, service, prob = entries.T
    return wait, service, prob


def hull(points):
    """Convex hull ordered counterclockwise, including one- and two-point cases."""
    points = sorted(set(map(tuple, points)))
    if len(points) <= 2:
        return [np.array(p) for p in points]

    def side(seq):
        chain = []
        for p in seq:
            while len(chain) >= 2:
                a, b = chain[-2:]
                signed_area = ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
                if signed_area > 0:
                    break
                chain.pop()
            chain.append(p)
        return chain[:-1]

    return [np.array(p) for p in side(points) + side(reversed(points))]


def clip(poly, a, b):
    """Intersect a polygon with a @ load <= b."""
    if not poly:
        return []
    result = []
    for p, q in zip(poly[-1:] + poly[:-1], poly):
        dp, dq = float(a @ p - b), float(a @ q - b)
        if (dp < 0 < dq) or (dq < 0 < dp):
            result.append(p + (q - p) * (dp / (dp - dq)))
        if dq <= 0:
            result.append(q)
    return result


def inside(poly, point):
    if len(poly) < 3:
        return False
    for p, q in zip(poly, poly[1:] + poly[:1]):
        edge, d = q - p, point - p
        if edge[0] * d[1] - edge[1] * d[0] < -1e-8:
            return False
    return True



def forward(model, price, k):
    """Solve the two-dimensional convex potential using active affine pieces."""
    if not model.eligible(k):
        raise ValueError("Compulsory load exceeds capacity")
    q = np.asarray(model.Q, float)
    t, c = np.array(model.t, float), np.array(model.c, float)
    cap = np.asarray([n * float(rate) for n, rate in zip(k, model.nu)])
    safe = np.array([float(hi) for _, hi in stable_box(model, k)])
    safe = np.minimum(safe, np.nextafter(cap, -np.inf))
    base = hull(np.asarray(model.vertices(), float))
    for j in range(2):
        base = clip(base, np.eye(2)[j], safe[j])
    lower, upper = [(np.array(v, float), float(a)) for v, a in model.e_planes()[0]], [
        (np.array(v, float), float(a)) for v, a in model.e_planes()[1]]
    h = float(model.H)
    planes = lower if h > 0 else upper if h < 0 else [(np.zeros(2), 0.)]
    phi = np.asarray(price, float) + t - float(model.V) * np.array(model.eta, float)
    candidates = []
    for v, offset in planes:
        poly = base
        for w, constant in planes:
            if h > 0:
                poly = clip(poly, w - v, offset - constant)
            elif h < 0:
                poly = clip(poly, v - w, constant - offset)
        if not poly:
            continue
        shift = phi + float(model.V) * h * v

        def derivative(j, load):
            w, service, _ = erlang(load, k[j], float(model.nu[j]))
            return shift[j] + c[j] * (w + service)

        def gradient(load):
            return np.array([derivative(j, load[j]) for j in range(2)])

        candidates.extend(poly)
        for a, b in zip(poly, poly[1:] + poly[:1]):
            change = b - a
            if max(abs(change)) <= 1e-14:
                continue

            def directional(s):
                return float(change @ gradient(a + s * change))

            if directional(0) < 0 < directional(1):
                alpha = brentq(directional, 0, 1, xtol=5e-15)
                candidates.append(a + alpha * change)
        roots = []
        for j in range(2):
            if not derivative(j, 0) < 0 < derivative(j, safe[j]):
                break
            roots.append(brentq(lambda load: derivative(j, load), 0, safe[j], xtol=1e-13))
        if len(roots) == 2 and inside(poly, np.array(roots)):
            candidates.append(np.array(roots))

    best = None
    for load in candidates:
        lo = max(v @ load + a for v, a in lower)
        hi = min(v @ load + a for v, a in upper)
        if lo > hi + 1e-7:
            continue
        e = lo if h > 0 else hi if h < 0 else (lo + hi) / 2
        y = np.array(model.inv, float) @ load
        x = np.maximum(0, np.r_[y - e * np.array([model.d, model.beta], float), e])
        actual = q @ x
        if np.any(actual >= cap):
            continue
        u, gap, residual = regret(model, k, price, x, actual)
        score = (gap + residual, float(np.max(np.abs(actual - load))))
        if best is None or score < best[0]:
            best = (score, x, actual, u, gap, residual)
    if best is None or best[4] > 1e-5 or best[5] > 2e-6:
        raise ArithmeticError(f"Forward equilibrium failed its numerical VI check: {best}")
    _, x, load, u, gap, residual = best
    return dict(x=x, load=load, utility=u, gap=gap, residual=residual)


def regret(model, k, price, x, load):
    wq, ws, _ = queue_values(model, k, load)
    u = float(model.V) - np.array(model.Q, float).T @ (
        np.asarray(price, float) + np.array(model.t, float) + np.array(model.c, float) * (wq + ws))
    tau_s, tau_e = max(0, *u[:2]), max(0, u[2])
    weights = np.r_[x, float(model.lam) - sum(x[:2]), float(model.E) - x[2]]
    errors = np.array([tau_s - u[0], tau_s - u[1], tau_e - u[2], tau_s, tau_e])
    if model.forced_e:
        errors[2] = errors[4] = 0
    residual = max(0, -float(weights.min()), max(errors[weights > FLOW_TOL], default=0))
    return u, float(np.maximum(0, weights) @ errors), residual

