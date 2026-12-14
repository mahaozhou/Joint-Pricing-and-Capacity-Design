"""Certified bounds for a feasible price, from exact rational VI evaluations."""
from fractions import Fraction as F
from itertools import combinations

from model.network import ZERO, dot, rational
from model.queueing import g, floor_grid, stable_box


def normalize_flow(model, x, mask=None, mandatory=None):
    sv, sf, e = [max(ZERO, v if isinstance(v, F) else rational(round(float(v), 13))) for v in x]
    if mask is not None:
        sv = sv if mask & 1 else ZERO
        sf = sf if mask & 2 else ZERO
    e = min(model.E, e)
    if model.forced_e:
        e = model.E
    elif mandatory == 0:
        e = ZERO
    elif mandatory == 2:
        e = model.E
    if sv + sf > model.lam or (mask is not None and not mask & 4):
        if sv + sf:
            sv, sf = sv * model.lam / (sv + sf), sf * model.lam / (sv + sf)
        elif model.lam and mask:
            return None
    return sv, sf, e


def utilities(model, k, p, x):
    load = model.load(x)
    generalized = tuple(p[j] + model.t[j] + g(model, k, j, load[j]) for j in range(2))
    return load, tuple(model.V - dot(q, generalized) for q in model.q)


def price_at_load(model, k, x):
    """Exact maximization of revenue on the Wardrop price polygon for a trial flow."""
    load = model.load(x)
    if any(load[j] >= k[j] * model.nu[j] for j in range(2)):
        return None
    constants = tuple(model.t[j] + g(model, k, j, load[j]) for j in range(2))
    q = model.q
    lines = [
        ((F(1), ZERO), model.phi[0]), ((-F(1), ZERO), -model.plo[0]),
        ((ZERO, F(1)), model.phi[1]), ((ZERO, -F(1)), -model.plo[1])
    ]

    def group(options):
        active = [(visit, benefit) for visit, benefit, flow in options if flow > 0]
        if not active:
            return
        ref, benefit_ref = active[0]
        for visit, benefit, flow in options:
            diff = tuple(a - b for a, b in zip(ref, visit))
            rhs = benefit_ref - benefit - dot(diff, constants)
            lines.append((diff, rhs))
            if flow > 0:
                lines.append((tuple(-d for d in diff), -rhs))

    outside = (ZERO, ZERO)
    group(((q[0], model.V, x[0]), (q[1], model.V, x[1]), (outside, ZERO, model.lam - sum(x[:2]))))
    if not model.forced_e:
        group(((q[2], model.V, x[2]), (outside, ZERO, model.E - x[2])))
    if model.ledger!="full":
        load=model.load((x[0],x[1],ZERO))
    best = None
    for ((a, b), u), ((c, d), v) in combinations(lines, 2):
        det = a * d - b * c
        if not det:
            continue
        p = ((u * d - v * b) / det, (a * v - c * u) / det)
        if all(dot(row, p) <= rhs for row, rhs in lines):
            if best is None or dot(p, load) > dot(best, load):
                best = p
    return best


def enclose_load(model, k, load, gap, bits=42):
    """Invert each monotone residual product with rational bisection."""
    if gap == 0:
        return tuple((z, z) for z in load)
    enclosure = []
    for j, x in enumerate(load):
        gx = g(model, k, j, x)
        safe_hi = max(x, stable_box(model, k)[j][1])

        def diff(u):
            return (g(model, k, j, u) - gx) * (u - x)

        lo, hi = ZERO, x
        if diff(lo) > gap:
            for _ in range(bits):
                mid = (lo + hi) / 2
                if diff(mid) > gap:
                    lo = mid
                else:
                    hi = mid
        left = lo
        lo, hi = x, safe_hi
        if diff(hi) > gap:
            for _ in range(bits):
                mid = (lo + hi) / 2
                if diff(mid) > gap:
                    hi = mid
                else:
                    lo = mid
        enclosure.append((left, hi))
    return tuple(enclosure)


def certify(model, k, p, x):
    p = tuple(map(rational, p))
    x = tuple(map(rational, x))
    if (len(p) != 2 or len(x) != 3 or any(not lo <= value <= hi for value, (lo, hi) in zip(p, model.price))
            or min(x) < 0 or sum(x[:2]) > model.lam or x[2] > model.E
            or (model.forced_e and x[2] != model.E)):
        raise ValueError("Witness must have feasible prices and trial flows")
    if any(load >= servers * rate for load, servers, rate in zip(model.load(x), k, model.nu)):
        return None
    load, u = utilities(model, k, p, x)
    e_opt = u[2] if model.forced_e else max(ZERO, u[2])
    gap = model.lam * max(ZERO, *u[:2]) + model.E * e_opt - dot(x, u)
    box = enclose_load(model, k, load, gap)
    flows = model.flow_box(box)
    if flows is None:
        raise ArithmeticError("Certified equilibrium interval unexpectedly empty")
    lo = sum(p[j] * box[j][0] for j in range(2)) + model.r * (flows["total"][0] - model.N)
    hi = sum(p[j] * box[j][1] for j in range(2)) + model.r * (flows["total"][1] - model.N)
    if model.ledger!="full":
        deduction=dot(p,model.q[2])+(model.r if model.ledger=="W" else ZERO)
        lo-=deduction*flows["x_E"][1]
        hi-=deduction*flows["x_E"][0]
    return lo, hi, {
        "k": list(k), "price": list(map(str, p)), "trial_x": list(map(str, x)),
        "trial_load": list(map(str, load)), "utility": list(map(str, u)), "VI": str(gap),
        "bounds": {key: list(map(str, pair)) for key, pair in flows.items()},
    }


def price_trial(model, k, price, initial=None):
    from model.equilibrium import forward

    # Prefer exact full-entry/zero witnesses when the floating equilibrium is on a face.
    price = tuple(min(hi, max(lo, v if isinstance(v, F) else floor_grid(rational(v))))
                  for v, (lo, hi) in zip(price, model.price))
    try:
        point = forward(model, price, k)["x"]
    except (ValueError, ArithmeticError):
        point = initial
    if point is None:
        point = (ZERO, ZERO, ZERO)
    raw = normalize_flow(model, point)
    mask = sum(i for i, z in ((1, raw[0]), (2, raw[1]), (4, model.lam - sum(raw[:2]))) if z > F("1e-9"))
    mandatory = 0 if raw[2] < F("1e-9") else 2 if model.E - raw[2] < F("1e-9") else 1
    snapped = normalize_flow(model, raw, mask or 4, mandatory)
    res = certify(model, k, price, snapped or raw)
    if res is not None and (res[1] - res[0]) > F("1e-5"):
        for fn in (sharpen_mixed_partial, sharpen_single_partial):
            sh = fn(model, k, res[2])
            if sh is not None and sh[0] >= res[0] and sh[1] <= res[1] and (sh[1] - sh[0]) < (res[1] - res[0]):
                res = sh
    return res


def sharpen_mixed_full(model, k, witness):
    """Refine a full strategic, mixed-entry trial on its fixed E face.

    The two paths' cost difference is strictly increasing along this face.
    Acceptance uses the same VI certificate, including all unused options.
    """
    x = tuple(map(F, witness["trial_x"]))
    p = tuple(map(F, witness["price"]))
    if not (min(x[:2]) > 0 and sum(x[:2]) == model.lam and x[2] in (ZERO, model.E)):
        return None
    e = x[2]
    window = F("1e-7")
    lo, hi = max(ZERO, x[0]-window), min(model.lam, x[0]+window)

    def diff(a):
        flow = (a, model.lam-a, e)
        load = model.load(flow)
        if any(z >= n*nu for z,n,nu in zip(load,k,model.nu)):
            return None
        _, u = utilities(model, k, p, flow)
        return u[1]-u[0]

    a, b = diff(lo), diff(hi)
    if a is None or b is None or not a <= 0 <= b:
        return None
    for _ in range(30):
        mid = (lo+hi)/2
        if diff(mid) < 0:
            lo = mid
        else:
            hi = mid
    v = (lo+hi)/2
    return certify(model, k, p, (v, model.lam-v, e))


def sharpen_mixed_partial(model, k, witness):
    """Refine a partial strategic, mixed-entry trial via exact U_v = U_f = 0 inversion.

    When both strategic entry options are active with partial participation in
    the recurrent network, U_v = U_f = 0 determines C_j = V * eta_j in each pool.
    """
    x = tuple(map(F, witness["trial_x"]))
    p = tuple(map(F, witness["price"]))
    if not (min(x[:2]) > 0 and sum(x[:2]) < model.lam and model.visits is None):
        return None
    av, d1, d2, af, de, ae = model.routing
    eta = (F(1) - av - d1, F(1) - af - d2)
    loads = []
    for j in range(2):
        target = model.V * eta[j]
        lo, hi = ZERO, k[j] * model.nu[j]
        if p[j] + model.t[j] + g(model, k, j, lo) >= target:
            return None
        for _ in range(128):
            mid = (lo + hi) / 2
            if p[j] + model.t[j] + g(model, k, j, mid) < target:
                lo = mid
            else:
                hi = mid
        loads.append(lo)
    fiber = model.fiber(tuple(loads))
    if not fiber:
        return None
    xf = fiber[0]
    if (min(xf) < 0 or sum(xf[:2]) > model.lam or xf[2] > model.E
            or (model.forced_e and xf[2] != model.E)):
        return None
    return certify(model, k, p, xf)


def sharpen_single_partial(model, k, witness):
    """Refine a partial single-channel strategic trial on a fixed E boundary face.

    Holding the inactive strategic channel at zero and x_E in {0, lambda_E},
    the active channel utility U_i(x_i) strictly decreases with x_i.
    """
    x = tuple(map(F, witness["trial_x"]))
    p = tuple(map(F, witness["price"]))
    if x[2] not in (ZERO, model.E) or (model.forced_e and x[2] != model.E):
        return None
    if (x[0] > 0) == (x[1] > 0):
        return None
    i = 0 if x[0] > 0 else 1
    e = x[2]
    if not (ZERO < x[i] < model.lam):
        return None
    hi = model.lam
    for j in range(2):
        qji = model.q[i][j]
        if qji > 0:
            cap_j = k[j] * model.nu[j] - e * model.q[2][j]
            if cap_j <= 0:
                return None
            hi = min(hi, cap_j / qji)
    lo = ZERO

    def ui(val):
        flow = (val, ZERO, e) if i == 0 else (ZERO, val, e)
        if any(ld >= n * nu for ld, n, nu in zip(model.load(flow), k, model.nu)):
            return F(-1)
        return utilities(model, k, p, flow)[1][i]

    if ui(lo) <= 0:
        return None
    for _ in range(135):
        mid = (lo + hi) / 2
        if ui(mid) > 0:
            lo = mid
        else:
            hi = mid
    flow = (lo, ZERO, e) if i == 0 else (ZERO, lo, e)
    return certify(model, k, p, flow)

