"""Steady state accounting in service-day units, with minutes/hours explicit."""
from fractions import Fraction as F
import math

from model.equilibrium import queue_values, regret
from model.network import Network

PATHS = ("v", "f", "E")
STATIONS = ("v", "f")
MINUTES = 480
HOURS = 8


def rank(rows):
    positive = [row for row in rows if any(row)]
    if not positive:
        return 0
    a, b = positive[0]
    return 2 if any(a*d-b*c != 0 for c, d in positive[1:]) else 1


def equalities(model, x, tol=1e-6):
    groups = [[(model.q[i], x[i], model.V) for i in range(2)] +
              [((0, 0), model.lam - sum(x[:2]), 0)]]
    if not model.forced_e:
        groups += [[(model.q[2], x[2], model.V), ((0, 0), model.E - x[2], 0)]]
    rows, rhs = [], []
    for group in groups:
        active = [(q, V) for q, flow, V in group if flow > tol]
        if not active:
            continue
        ref, V0 = active[0]
        for q, V in active[1:]:
            rows.append(tuple(a-b for a, b in zip(q, ref)))
            rhs.append(V-V0)
    return rows, rhs


def transitions(model):
    av, d1, d2, af, de, ae = model.routing
    pairs = []
    for i, (qv, qf) in enumerate(model.q):
        first_e = F(i == 2)
        if model.visits == 2:
            qv, qf = F(i == 0), F(i != 0)
        regular_f = qf - first_e
        same = av*qv + af*regular_f + ae*first_e
        cross = d1*qv + d2*regular_f + de*first_e
        assert same + cross == sum(model.q[i]) - 1
        pairs.append((same, cross))
    return pairs


def snapshot(model, k, p, x, *, claim_equilibrium=True):
    k, p, x = tuple(k), tuple(map(float, p)), tuple(map(float, x))
    q = [tuple(map(float, a)) for a in model.q]
    cv, cf = map(float, model.c)
    l, E = map(float, model.demand)
    cap = [n*float(rate) for n, rate in zip(k, model.nu)]
    load = [sum(x[i]*q[i][j] for i in range(3)) for j in range(2)]
    fees = sum(z*f for z, f in zip(load, p))
    S, X = sum(x[:2]), sum(x)
    penalty = float(model.r) * (l+E-X)
    initial = [x[0], x[1]+x[2]]
    row = dict(kv=k[0], kf=k[1], pv=p[0], pf=p[1], xv=x[0], xf=x[1], xE=x[2], S=S, X=X, stable=True,
               side_E=("absent" if E == 0 else "zero" if x[2] <= 1e-6 else "full" if E-x[2] <= 1e-6 else "partial"),
               side_S=("absent" if l == 0 else "zero" if S <= 1e-6 else "full" if l-S <= 1e-6 else "partial"),
               entrance=("none" if S <= 1e-6 else "online" if x[1] <= 1e-6 else "offline" if x[0] <= 1e-6 else "mixed"),
               fraction_S=(S/l if l else None), fraction_E=(x[2]/E if E else None),
               fraction_all=(X/(l+E) if l+E else None), online_share=(x[0]/X if X else None),
               balk_S=l-S, balk_E=E-x[2], revenue=fees, penalty=penalty, objective=fees-penalty,
               medical_value=float(model.V)*X, travel_total=float(model.T)*load[1],
               rank=(rank(equalities(model, x)[0]) if claim_equilibrium else None))
    pairs = transitions(model)
    row["same_visits"] = sum(z*float(a[0]) for z, a in zip(x, pairs))
    row["cross_visits"] = sum(z*float(a[1]) for z, a in zip(x, pairs))
    row["doctor_hours"] = HOURS * sum(z/float(nu) for z, nu in zip(load, model.nu))
    row["completion_flow"] = X
    row["utilization_peak"] = max(z/n for z, n in zip(load, cap))
    row["pv_cap"] = abs(p[0]-float(model.phi[0])) <= 1e-7
    row["pf_cap"] = abs(p[1]-float(model.phi[1])) <= 1e-7
    for j, name in enumerate(STATIONS):
        row.update({f"load_{name}": load[j], f"cap_{name}": cap[j], f"util_{name}": load[j]/cap[j],
                    f"first_{name}": initial[j], f"followup_{name}": load[j]-initial[j]})
    if any(z >= n for z, n in zip(load, cap)):
        row["stable"] = False
        # Revenue here is only a nominal workload extrapolation. There is no steady objective.
        row["nominal_fees_unstable"] = fees
        row["objective"] = row["revenue"] = row["completion_flow"] = None
        return row
    w, s, pw = queue_values(model, k, load)
    w, s, pw = (tuple(map(float, a)) for a in (w,s,pw))
    time = tuple(a+b for a,b in zip(w,s))
    weighted_time = (cv*time[0], cf*time[1])
    row["time_total"] = sum(z*c for z, c in zip(load, weighted_time))
    for j, name in enumerate(STATIONS):
        row.update({f"wait_{name}_min": MINUTES*w[j], f"service_{name}_min": MINUTES*s[j],
                    f"sojourn_{name}_min": MINUTES*time[j], f"delay_{name}": pw[j]})
    path_metrics = []
    for i, (qv, qf) in enumerate(q):
        a = dict(visits_v=qv, visits_f=qf, visits=qv+qf, wait_min=MINUTES*(qv*w[0]+qf*w[1]),
                 service_min=MINUTES*(qv*s[0]+qf*s[1]), sojourn_min=MINUTES*(qv*time[0]+qf*time[1]),
                 fee=qv*p[0]+qf*p[1], travel=qf*float(model.T),
                 time_cost=qv*weighted_time[0]+qf*weighted_time[1], medical=float(model.V),
                 same_visits=float(pairs[i][0]), cross_visits=float(pairs[i][1]),
                 doctor_hours=HOURS*(qv/float(model.nu[0])+qf/float(model.nu[1])))
        a["utility"] = a["medical"]-a["fee"]-a["travel"]-a["time_cost"]
        path_metrics.append(a)
        row.update({f"path_{PATHS[i]}_{name}": z for name, z in a.items()})
        row[f"path_{PATHS[i]}_used"] = x[i] > 1e-6
    row["rent"] = sum(z*a["utility"] for z,a in zip(x, path_metrics))
    row["fee_identity_error"] = row["revenue"] - (
        row["medical_value"]-row["travel_total"]-row["time_total"]-row["rent"])
    for group, ix in (("strategic", (0, 1)), ("mandatory", (2,)), ("all", (0, 1, 2))):
        count = sum(x[i] for i in ix)
        for name in path_metrics[0]:
            row[f"{group}_{name}"] = (sum(x[i]*path_metrics[i][name] for i in ix)/count
                                      if count > 1e-9 else None)
    if claim_equilibrium:
        _, row["vi_float"], row["residual"] = regret(model, k, p, x, load)
        row["residual"] = float(row["residual"])
    return row


def evidence(record, entry=None):
    if not record["allocations"]:
        return {}
    best = entry or max(record["allocations"], key=lambda a: F(a["lower"]))
    w = best["witness"]
    if not w:
        return {}
    model = Network(**record["parameters"])
    ans = snapshot(model, best["k"], list(map(F, w["price"])), list(map(F, w["trial_x"])))
    ans["vi_exact"] = w["VI"]
    ans["vi_enclosure"] = w["bounds"]
    ans["all_optima_enclosure"] = record["optimal_envelope"]
    ans["contending_allocations"] = record["contending_allocations"]
    return ans
