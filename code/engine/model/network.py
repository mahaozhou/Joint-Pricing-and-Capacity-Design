"""Exact two-pool routing, load polytope and patient-flow recovery."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product

ZERO = F(0)
ONE = F(1)


def rational(value):
    return value if isinstance(value, F) else F(str(value))


def dot(left, right):
    return sum((x * y for x, y in zip(left, right)), ZERO)


def affine_range(coeff, box, offset=ZERO):
    terms = [sorted((a * lo, a * hi)) for a, (lo, hi) in zip(coeff, box)]
    return offset + sum(t[0] for t in terms), offset + sum(t[1] for t in terms)


@dataclass(frozen=True)
class Network:
    """Units are service days and common monetary units. Routing order av,d1,d2,af,de,ae."""
    routing: tuple
    demand: tuple
    nu: tuple
    c: tuple
    K: int
    V: F
    T: F
    r: F
    price: tuple
    visits: int | None = None
    forced_e: bool = False
    ledger: str = "full"   # W = strategic payoff, P = retain both penalties


    def __post_init__(self):
        for key in ("routing", "demand", "nu", "c"):
            object.__setattr__(self, key, tuple(map(rational, getattr(self, key))))
        for key in ("V", "T", "r"):
            object.__setattr__(self, key, rational(getattr(self, key)))
        object.__setattr__(self, "price", tuple(tuple(map(rational, b)) for b in self.price))
        av, d1, d2, af, de, ae = self.routing
        a, b = ONE - av, ONE - af
        det = a * b - d1 * d2
        if min(self.routing) < 0 or max(av + d1, af + d2, de + ae) > 1 or det <= 0:
            raise ValueError("Routing needs nonnegative substochastic rows and spectral radius < 1")
        if (not isinstance(self.K, int) or self.K < 2 or len(self.demand) != 2
                or len(self.nu) != 2 or len(self.c) != 2 or len(self.price) != 2
                or min(self.demand) < 0 or min(self.nu) <= 0 or min(self.c) <= 0
                or self.V <= 0 or min(self.T, self.r) < 0
                or any(not 0 <= lo <= hi for lo, hi in self.price)):
            raise ValueError("Invalid capacity, utility, demand or price parameters")
        qv = (b / det, d1 / det)
        qf = (d2 / det, a / det)
        qe = (de * qv[0] + ae * qf[0], ONE + de * qv[1] + ae * qf[1])
        inv = ((a, -d2), (-d1, b))
        if self.visits is not None:
            # Matched model D caps the total course at two visits including the first.
            if self.visits != 2:
                raise ValueError("The implemented total-visit cap is two")
            qv, qf, qe = (ONE + av, d1), (d2, ONE + af), (de, ONE + ae)
            det_q = qv[0] * qf[1] - qf[0] * qv[1]
            inv = ((qf[1] / det_q, -qf[0] / det_q), (-qv[1] / det_q, qv[0] / det_q))
        d, beta = (dot(row, qe) for row in inv)
        eta = tuple(map(sum, zip(*inv)))
        names = {
            "a": a, "b": b, "d1": d1, "d2": d2, "delta": det,
            "d": d, "beta": beta, "H": d + beta - ONE,
            "M": d + beta, "q": (qv, qf, qe),
            "Q": tuple(zip(qv, qf, qe)), "eta": eta,
            "inv": inv, "lam": self.demand[0],
            "E": self.demand[1], "N": sum(self.demand), "t": (ZERO, self.T),
            "plo": tuple(l for l, _ in self.price), "phi": tuple(u for _, u in self.price),
        }
        for name, value in names.items():
            object.__setattr__(self, name, value)

    def record(self):
        return {
            "routing": list(map(str, self.routing)), "demand": list(map(str, self.demand)),
            "nu": list(map(str, self.nu)), "c": list(map(str, self.c)), "K": self.K,
            **({"ledger":self.ledger} if self.ledger!="full" else {}),
            "V": str(self.V), "T": str(self.T), "r": str(self.r),
            "price": [list(map(str, bounds)) for bounds in self.price],
            **({"visits": self.visits} if self.visits is not None else {}),
            **({"forced_e": True} if self.forced_e else {}),
        }

    def load(self, x):
        return tuple(dot(row, x) for row in self.Q)

    def eligible(self, k):
        return not self.forced_e or all(self.E * q < n * rate
                                       for q, n, rate in zip(self.q[2], k, self.nu))

    def vertices(self):
        e_values = (self.E,) if self.forced_e else (ZERO, self.E)
        return tuple(self.load((v, f, e)) for (v, f), e in
                     product(((ZERO, ZERO), (self.lam, ZERO), (ZERO, self.lam)), e_values))

    def e_planes(self):
        """Affine lower/upper bounds on E flow as functions of two loads."""
        if self.forced_e:
            fixed = [((ZERO, ZERO), self.E)]
            return fixed, fixed
        yv, yf = self.inv
        lower = [((ZERO, ZERO), ZERO)]
        upper = [((ZERO, ZERO), self.E)]
        if self.beta:
            upper.append((tuple(v / self.beta for v in yf), ZERO))
        if self.d:
            target = upper if self.d > 0 else lower
            target.append((tuple(v / self.d for v in yv), ZERO))
        if self.M:
            lower.append((tuple(v / self.M for v in self.eta), -self.lam / self.M))
        return lower, upper

    def fiber(self, load):
        """Entire equilibrium-flow fiber conditional on an equilibrium load."""
        yv, yf = map(lambda row: dot(row, load), self.inv)
        if self.forced_e:
            x = (yv - self.d * self.E, yf - self.beta * self.E, self.E)
            if min(x) < 0 or sum(x[:2]) > self.lam:
                raise ValueError("Infeasible forced-entry load")
            return x, x
        if ((not self.d and yv < 0) or (not self.beta and yf < 0)
                or (not self.M and yv + yf > self.lam)):
            raise ValueError("Infeasible load")
        lower, upper = self.e_planes()
        low = max(dot(row, load) + offset for row, offset in lower)
        high = min(dot(row, load) + offset for row, offset in upper)
        if low > high:
            raise ValueError("Infeasible load")
        if self.H > 0:
            high = low
        elif self.H < 0:
            low = high
        return tuple((yv - self.d * e, yf - self.beta * e, e) for e in (low, high))

    def flow_box(self, load_box, strategic_mask=7, mandatory_code=1):
        """One-sided interval enclosure, over all equilibria in a load box."""
        lows, highs = self.e_planes()
        lower_bounds = [affine_range(v, load_box, t) for v, t in lows]
        upper_bounds = [affine_range(v, load_box, t) for v, t in highs]
        low = max(a for a, _ in lower_bounds)
        high = min(b for _, b in upper_bounds)
        if self.H > 0:
            high = min(high, max(b for _, b in lower_bounds))
        elif self.H < 0:
            low = max(low, min(a for a, _ in upper_bounds))
        if mandatory_code == 0:
            low, high = max(low, ZERO), min(high, ZERO)
        elif mandatory_code == 2:
            low, high = max(low, self.E), min(high, self.E)
        if low > high:
            return None
        y = [affine_range(v, load_box) for v in self.inv]
        ysum = affine_range(self.eta, load_box)

        def extent(ybox, a, maximum, enabled=True):
            lo, hi = sorted((-a * low, -a * high))
            return max(ZERO, ybox[0] + lo), min(maximum if enabled else ZERO, ybox[1] + hi)

        out = {
            "load_v": load_box[0], "load_f": load_box[1], "x_E": (low, high),
            "x_v": extent(y[0], self.d, self.lam, bool(strategic_mask & 1)),
            "x_f": extent(y[1], self.beta, self.lam, bool(strategic_mask & 2)),
            "strategic": extent(ysum, self.M, self.lam),
            "total": extent(ysum, self.H, self.N),
        }
        if not strategic_mask & 4:
            out["strategic"] = (self.lam, self.lam)
            out["total"] = max(out["total"][0], self.lam + low), min(out["total"][1], self.lam + high)
        if any(a > b for a, b in out.values()):
            return None
        return out

