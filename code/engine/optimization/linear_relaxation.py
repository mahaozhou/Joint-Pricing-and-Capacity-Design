"""V2 workload-box LP and exact rational residual certificates."""
from fractions import Fraction as F
from itertools import product

from model.network import ZERO, dot
from model.queueing import ceil_grid, floor_grid, g, slopes

NVAR = 13
SUPPORTS = tuple(product(range(1, 8), range(3)))

def supports(model):
    return tuple((mask, es) for mask, es in SUPPORTS if not model.forced_e or es == 2)

def relaxation(model, k, box, mask, es):
    A, b, E, d = [], [], [], []

    def row():
        return [ZERO] * (NVAR + 2 * (model.ledger!="full"))

    def inequality(v, rhs):
        A.append(v)
        b.append(rhs)

    def equality(v, rhs):
        E.append(v)
        d.append(rhs)

    s = row()
    s[:2] = [F(1)] * 2
    inequality(s, model.lam)
    if not mask & 4:
        equality(s, model.lam)
    for i, visits in enumerate(model.q):
        if (i < 2 and model.lam == 0) or (i == 2 and model.E == 0):
            continue
        v = row()
        v[3:5] = v[5:7] = [-z for z in visits]
        v[7 if i < 2 else 8] = F(-1)
        rhs = dot(visits, model.t) - model.V
        if i != 2 or not model.forced_e:
            inequality(v, rhs)
        if (i < 2 and mask & (1 << i)) or (i == 2 and (es != 0 or model.forced_e)):
            equality(v, rhs)
    v = row()
    v[:3] = [dot(q, model.t) - model.V for q in model.q]
    v[7:9] = [model.lam, model.E]
    v[9:13] = [F(1)] * 4
    equality(v, ZERO)
    gb = []
    for j, (lo, hi) in enumerate(box):
        visits = model.Q[j]
        gl, gu = g(model, k, j, lo), g(model, k, j, hi)
        pounds = floor_grid(gl), ceil_grid(gu)
        gb.append(pounds)
        v = row()
        v[:3] = visits
        inequality(v, hi)
        inequality([-a for a in v], -lo)
        if lo < hi:
            dl, du = slopes(lo, hi, k[j], model.nu[j], model.c[j])
            pairs = [(lo, gl, dl, du), (hi, gu, du, dl)]
            for anchor, value, lower_slope, upper_slope in pairs:
                v = row()
                v[:3] = [lower_slope * z for z in visits]
                v[5 + j] = F(-1)
                inequality(v, lower_slope * anchor - floor_grid(value))
                v = row()
                v[:3] = [-upper_slope * z for z in visits]
                v[5 + j] = F(1)
                inequality(v, ceil_grid(value) - upper_slope * anchor)
        for wy, yz, (wl, wu) in ((3 + j, 9 + j, model.price[j]), (5 + j, 11 + j, pounds)):
            for lx, wx, sign in ((lo, wl, -1), (hi, wu, -1), (lo, wu, 1), (hi, wl, 1)):
                v = row()
                v[yz] = F(sign)
                v[wy] = -sign * lx
                v[:3] = [-sign * wx * z for z in visits]
                inequality(v, -sign * lx * wx)
    flow = model.flow_box(box, mask, es)
    if flow is None:
        return None
    bounds = [flow["x_v"], flow["x_f"], flow["x_E"]] + list(model.price) + gb
    min_e = (model.V - dot(model.q[2], tuple(model.phi[j] + model.t[j] + gb[j][1] for j in range(2)))
             if model.forced_e else ZERO)
    bounds += [(ZERO, ZERO if mask & 4 else model.V), (min_e, model.V if es == 2 else ZERO)]
    bounds += [(ZERO, box[j][1] * model.phi[j]) for j in range(2)]
    bounds += [(ZERO, box[j][1] * gb[j][1]) for j in range(2)]
    objective = row()
    objective[:3] = [model.r] * 3
    objective[9:11] = [F(1), F(1)]
    if model.ledger!="full":
        if not model.H: raise ValueError("Diagnostic requires identifiable flows")
        if model.ledger=="W": objective[2]=ZERO # restore constant rE for reporting
        lo,hi=flow["x_E"]
        for j,(pl,pu) in enumerate(model.price):
            idx=13+j
            bounds.append((lo*pl,hi*pu))
            objective[idx]=-model.q[2][j]
            for x0,p0,sign in ((lo,pl,-1),(hi,pu,-1),(lo,pu,1),(hi,pl,1)):
                v=row()
                v[idx]=F(sign)
                v[2]=-sign*p0
                v[3+j]=-sign*x0
                inequality(v,-sign*x0*p0)
    return objective, A, b, E, d, bounds


def residual_upper(lp, mu, xi):
    c, A, b, E, d, bounds = lp
    if len(mu) != len(A) or len(xi) != len(E) or any(z < 0 for z in mu):
        raise ValueError("Invalid dual-certificate dimensions or signs")
    residual = list(c)
    for multiplier, row in list(zip(mu, A)) + list(zip(xi, E)):
        if multiplier:
            for i, coeff in enumerate(row):
                if coeff:
                    residual[i] -= multiplier * coeff
    return dot(mu, b) + dot(xi, d) + sum(max(z * lo, z * hi) for z, (lo, hi) in zip(residual, bounds))


def artificial(lp):
    c, A, b, E, d, bounds = lp
    rows = [row + [F(-1)] for row in A + E + [[-z for z in row] for row in E]]
    rhs = b + d + [-z for z in d]
    v = [lo for lo, _ in bounds]
    upper = max(ZERO, *(dot(row[:-1], v) - h for row, h in zip(rows, rhs))) + 1
    return [ZERO] * len(c) + [F(-1)], rows, rhs, [], [], bounds + [(ZERO, upper)]


def _oracle(lp, scaled):
    import numpy as np
    from scipy.optimize import linprog

    c, A, b, E, d, bounds = lp
    lo = [a for a, _ in bounds]
    width = [b - a for a, b in bounds]
    if not scaled:
        ascale, escale, oscale = [F(1)] * len(A), [F(1)] * len(E), F(1)
    else:
        def scaled_rows(rows, rhs):
            z = [[a * w for a, w in zip(row, width)] for row in rows]
            h = [b - dot(row, lo) for row, b in zip(rows, rhs)]
            scales = [max(abs(b), *(abs(a) for a in row)) or F(1) for row, b in zip(z, h)]
            return [[a / sc for a in row] for row, sc in zip(z, scales)], [v / sc for v, sc in zip(h, scales)], scales

        A, b, ascale = scaled_rows(A, b)
        E, d, escale = scaled_rows(E, d)
        c = [a * w for a, w in zip(c, width)]
        oscale = max(F(1), *(abs(a) for a in c))
        bounds = [(ZERO, F(bool(w))) for w in width]
    try:
        result = linprog([-float(z / oscale) for z in c],
                         A_ub=np.array(A, float) if A else None, b_ub=np.array(b, float) if A else None,
                         A_eq=np.array(E, float) if E else None, b_eq=np.array(d, float) if E else None,
                         bounds=np.array(bounds, float), method="highs",
                         options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
    except (ValueError, OverflowError):
        return None
    if not result.success:
        return None
    mu = [max(ZERO, F(str(-float(z))) * oscale / sc) for z, sc in zip(result.ineqlin.marginals, ascale)]
    xi = [F(str(-float(z))) * oscale / sc for z, sc in zip(result.eqlin.marginals, escale)]
    x = np.array(lo, float) + np.array(width, float) * result.x if scaled else result.x
    return residual_upper(lp, mu, xi), x, mu, xi


def node_upper(model, k, box, mask, es):
    lp = relaxation(model, k, box, mask, es)
    if lp is None:
        return None, None, {"method": "flow-empty"}
    aug = None
    for scaled in (False, True):
        cand = _oracle(lp, scaled)
        if cand:
            bound, x, mu, xi = cand
            proof = {"method": "dual", "mu": list(map(str, mu)), "xi": list(map(str, xi))}
            return bound - model.r * model.N, x, proof
        if aug is None:
            aug = artificial(lp)
        cand = _oracle(aug, scaled)
        if cand and cand[0] < 0:
            return None, None, {"method": "artificial", "mu": list(map(str, cand[2]))}
    return box_upper(model, lp), None, {"method": "box"}


def box_upper(model, lp):
    c, A, b, E, d, bounds = lp
    return residual_upper(lp, [ZERO] * len(A), [ZERO] * len(E)) - model.r * model.N


def checked_leaf_bound(model, k, box, mask, es, proof):
    """Rebuild and check a leaf from exact model parameters and its multipliers."""
    lp = relaxation(model, k, box, mask, es)
    method = proof["method"]
    if method == "flow-empty":
        if lp is not None:
            raise ValueError("Invalid empty-flow witness")
        return None
    if lp is None:
        raise ValueError("LP certificate on an empty flow box")
    if method == "artificial":
        if residual_upper(artificial(lp), list(map(F, proof["mu"])), []) >= 0:
            raise ValueError("Insufficient infeasibility certificate")
        return None
    if method == "box":
        return box_upper(model, lp)
    if method == "dual":
        return residual_upper(lp, list(map(F, proof["mu"])), list(map(F, proof["xi"]))) - model.r * model.N
    raise ValueError("Unknown leaf certificate")

