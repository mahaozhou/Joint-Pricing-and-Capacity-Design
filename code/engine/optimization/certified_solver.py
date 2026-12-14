"""Finite-prefix certified branch-and-bound with an independently replayable leaf cover."""
import heapq
import time
from fractions import Fraction as F

from model.network import ZERO, dot, rational
from model.queueing import stable_box
from .linear_relaxation import checked_leaf_bound, node_upper, supports
from .witness import (certify, normalize_flow, price_at_load, price_trial,
                      sharpen_mixed_full, sharpen_mixed_partial, sharpen_single_partial)


def halves(model, k, box):
    j = max(range(2), key=lambda i: (box[i][1] - box[i][0]) / (model.nu[i] * k[i]))
    a, b = box[j]
    if a == b:
        return None
    mid = (a + b) / 2
    left, right = list(box), list(box)
    left[j], right[j] = (a, mid), (mid, b)
    return tuple(left), tuple(right)


def summarize(model, cases, eps, lb, uppers, envelopes, meta):
    bounds, modes = [], []
    for k, record in cases.items():
        lower, witness = record
        upper = uppers[k]
        if upper < lower:
            raise ArithmeticError(f"Certificate upper below known feasible value for {k}")
        bounds.append(dict(k=k, lower=str(lower), upper=str(upper), witness=witness))
        if upper >= lb:
            modes.append(k)
    upper = max(uppers.values())
    return {
        **meta, "parameters": model.record(), "epsilon": str(eps),
        "lower_exact": str(lb), "upper_exact": str(upper), "gap_exact": str(upper - lb),
        "upper": float(upper), "lower": float(lb), "gap": float(upper - lb),
        "status": "certified" if upper - lb <= eps else "gap_open",
        "contending_allocations": modes, "allocations": bounds,
        "optimal_envelope": {name: list(map(str, pair)) for name, pair in envelopes.items()},
    }


def solve(model, epsilon="0.1", seconds=None, *, exhaustive=False, max_nodes=100_000, fixed_kv=None, warm=None):
    """All 21 roots per allocation. Any unfinished tree is returned with valid bounds.

    exhaustive=True asks for the same target gap separately for each allocation.
    If no feasible price or lower candidate is found, J >= -r*N is still valid.
    A fixed-price box uses one verified equilibrium per allocation as a shortcut.
    """
    eps = rational(epsilon)
    if eps <= 0 or (seconds is not None and seconds < 0) or max_nodes < 0:
        raise ValueError("Require epsilon > 0 and nonnegative limits")
    start = time.monotonic()
    configs = [(kv, model.K - kv) for kv in range(1, model.K)]
    if fixed_kv is not None:
        restricted = (fixed_kv, model.K - fixed_kv)
        if restricted not in configs:
            raise ValueError("Requested allocation is outside the legal integer range")
        configs = [restricted]
    configs = [k for k in configs if model.eligible(k)]
    if not configs:
        return {"parameters": model.record(), "epsilon": str(eps), "fixed_kv": fixed_kv,
                "status": "infeasible", "method": "forced-load-infeasible", "allocations": [],
                "contending_allocations": [], "optimal_envelope": {}, "leaves": [],
                "lower": None, "upper": None, "gap": None, "seconds": 0, "nodes": 0, "roots": 0}
    modes = supports(model)
    cases = dict.fromkeys(configs, (-model.r * model.N, None))
    leaves = {}
    queue = []
    nodes = 0
    count = 0
    inc = -model.r * model.N

    def update(k, trial):
        nonlocal inc
        if trial is not None and (trial[0] > cases[k][0] or cases[k][1] is None):
            cases[k] = (trial[0], trial[2])
            inc = max(inc, trial[0])

    def threshold(k):
        return (cases[k][0] if exhaustive else inc) + eps

    def union(items):
        combined = {}
        for f in items:
            if f:
                for name, (lo, hi) in f.items():
                    old = combined.get(name, (lo, hi))
                    combined[name] = min(old[0], lo), max(old[1], hi)
        return combined

    if warm is not None:
        from .certificate_verification import verify
        if (warm["parameters"] != model.record() or warm["fixed_kv"] != fixed_kv
                or warm["method"] != "workload-bb"):
            raise ValueError("Incompatible cached branch tree")
        verify(warm)
        for row in warm["allocations"]:
            w = row["witness"]
            if w is not None:
                k = tuple(row["k"])
                update(k, certify(model, k, w["price"], w["trial_x"]))
        for leaf in warm["leaves"]:
            k = (leaf["kv"],model.K-leaf["kv"])
            mask, es, path, proof = (leaf[s] for s in ("mask","es","path","proof"))
            box = stable_box(model,k)
            for tag in path:
                box = halves(model,k,box)[int(tag)]
            ub = checked_leaf_bound(model,k,box,mask,es,proof)
            key = k,mask,es,path
            leaves[key] = (box,ub,proof)
            if ub is not None and ub > threshold(k):
                count += 1
                heapq.heappush(queue,(-ub,count,key))
    elif model.plo == model.phi:
        for k in configs:
            trial = price_trial(model, k, model.plo)
            update(k, trial)
        # A one-price configuration can be exhausted by VI alone if sufficiently sharp.
        if all(cases[k][1] is not None for k in configs):
            fixed = {k: certify(model, k, model.plo, cases[k][1]["trial_x"]) for k in configs}
            for k, old in fixed.items():
                if old[1] >= (old[0] if exhaustive else inc) + eps:
                    cur = old
                    for fn in (sharpen_mixed_full, sharpen_single_partial, sharpen_mixed_partial):
                        new = fn(model, k, cur[2])
                        if new and new[0] >= cur[0] and new[1] <= cur[1]:
                            cur = new
                            fixed[k] = cur
                            cases[k] = cur[0], cur[2]
                            inc = max(inc, cur[0])
                        if cur[1] < (cur[0] if exhaustive else inc) + eps:
                            break
            uppers = {k: t[1] for k, t in fixed.items()}
            local_gaps = [fixed[k][1] - fixed[k][0] for k in configs]
            if (max(local_gaps) if exhaustive else max(uppers.values()) - inc) <= eps:
                fields = union({n: tuple(map(F, b)) for n, b in fixed[k][2]["bounds"].items()}
                               for k in configs if uppers[k] >= inc)
                return summarize(model, cases, eps, inc, uppers, fields, {
                    "method": "fixed-price-vi", "nodes": 0, "roots": 0, "fixed_kv": fixed_kv,
                    "seconds": round(time.monotonic() - start, 3), "leaves": [],
                })
    else:
        for k in configs:
            update(k, price_trial(model, k, model.plo))
            update(k, price_trial(model, k, model.phi))

    def push(k, box, mask, es, path):
        nonlocal count
        ub, z, proof = node_upper(model, k, box, mask, es)
        key = (k, mask, es, path)
        leaves[key] = (box, ub, proof)
        if ub is None or ub <= threshold(k):
            return
        if z is not None:
            x = normalize_flow(model, z[:3], mask, es)
            if x is not None:
                p = price_at_load(model, k, x)
                if p is not None:
                    potential = dot(p, model.load(x)) + model.r * (sum(x) - model.N)
                    if model.ledger!="full":
                        potential-=x[2]*(dot(p,model.q[2])+(model.r if model.ledger=="W" else ZERO))
                    if potential > cases[k][0]:
                        update(k, certify(model, k, p, x))
            if path == "" or nodes % 16 == 0:
                update(k, price_trial(model, k, z[3:5], x))
        if ub > threshold(k):
            count += 1
            heapq.heappush(queue, (-ub, count, key))

    if warm is None:
        for k in configs:
            for mask, es in modes:
                push(k, stable_box(model, k), mask, es, "")
    while queue and nodes < max_nodes and (seconds is None or time.monotonic() - start < seconds):
        negative, _, key = heapq.heappop(queue)
        k, mask, es, path = key
        box, _, _ = leaves[key]
        if -negative <= threshold(k):
            continue
        children = halves(model, k, box)
        if children is None:
            continue
        del leaves[key]
        nodes += 1
        for tag, child in zip("01", children):
            push(k, child, mask, es, path + tag)

    uppers = {}
    fields = []
    proof = []
    for (k, mask, es, path), (box, ub, cert) in sorted(leaves.items()):
        proof.append({"kv": k[0], "mask": mask, "es": es, "path": path, "proof": cert})
        if ub is not None:
            uppers[k] = max(ub, uppers.get(k, ub))
            if ub >= inc:
                fields.append(model.flow_box(box, mask, es))
    return summarize(model, cases, eps, inc, uppers, union(fields), {
        "method": "workload-bb", "nodes": nodes, "fixed_kv": fixed_kv, "roots": len(configs) * len(modes),
        "seconds": round(time.monotonic() - start, 3), "leaves": proof,
    })

