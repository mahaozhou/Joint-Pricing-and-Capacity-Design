"""Replay certificates without SciPy or float computations."""
import argparse
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path

from model.network import Network
from model.queueing import stable_box
from .certified_solver import halves
from .linear_relaxation import checked_leaf_bound, supports
from .witness import certify


def verify(record):
    model = Network(**record["parameters"])
    eps = F(record["epsilon"])
    entries = record["allocations"]
    keys = [tuple(entry["k"]) for entry in entries]
    ks = [(kv, model.K - kv) for kv in range(1, model.K)]
    fixed_kv = record.get("fixed_kv")
    if fixed_kv is not None:
        allocation = (fixed_kv, model.K - fixed_kv)
        if allocation not in ks:
            raise ValueError("Invalid allocation restriction")
        ks = [allocation]
    ks = [k for k in ks if model.eligible(k)]
    if eps > 0 and not ks and not keys and record["method"] == "forced-load-infeasible" and record["status"] == "infeasible":
        return "infeasible"
    if keys != ks or eps <= 0:
        raise ValueError("Missing allocation or invalid tolerance")
    uppers, lowers, leaf_bounds = {}, {}, []
    for entry, k in zip(entries, ks):
        w = entry["witness"]
        trial = None if w is None else certify(model, k, w["price"], w["trial_x"])
        if w is not None and (trial is None or trial[2] != w):
            raise ValueError("Allocation witness fields differ")
        lowers[k] = -model.r * model.N if w is None else trial[0]
        if F(entry["lower"]) != lowers[k]:
            raise ValueError("Allocation lower certificate differs")
        if record["method"] == "fixed-price-vi":
            if w is None or model.plo != model.phi:
                raise ValueError("Invalid fixed-price certificate")
            test = trial
            uppers[k] = test[1]
            leaf_bounds.append((test[1], {name: tuple(map(F, pair)) for name, pair in test[2]["bounds"].items()}))

    if record["method"] == "workload-bb":
        cover = {}
        for entry in record["leaves"]:
            k = (entry["kv"], model.K - entry["kv"])
            root = k, entry["mask"], entry["es"]
            path = entry["path"]
            if (k not in ks or root[1:] not in supports(model) or set(path) - set("01") or
                    path in cover.setdefault(root, {})):
                raise ValueError("Malformed or duplicate leaf")
            cover[root][path] = entry["proof"]
        roots = {(k, mask, es) for k, (mask, es) in product(ks, supports(model))}
        if set(cover) != roots:
            raise ValueError("Incomplete set of roots")
        for root in roots:
            k, mask, es = root
            leaves = cover[root]
            used = set()
            todo = [(stable_box(model, k), "")]
            prefixes = {path[:i] for path in leaves for i in range(len(path))}
            while todo:
                box, path = todo.pop()
                if path not in leaves:
                    children = halves(model, k, box)
                    if path not in prefixes or children is None:
                        raise ValueError("Incomplete search tree")
                    todo.extend((child, path + suffix) for child, suffix in zip(children, "01"))
                    continue
                used.add(path)
                bound = checked_leaf_bound(model, k, box, mask, es, leaves[path])
                if bound is None:
                    continue
                uppers[k] = max(uppers.get(k, bound), bound)
                leaf_bounds.append((bound, model.flow_box(box, mask, es)))
            if used != set(leaves):
                raise ValueError("Overlapping search tree leaves")
    if not uppers:
        raise ValueError("Missing upper certificates")
    for entry, k in zip(entries, ks):
        if F(entry["upper"]) != uppers[k] or uppers[k] < lowers[k]:
            raise ValueError("Allocation upper certificate differs")
    lo, hi = max(lowers.values()), max(uppers.values())
    expected = "certified" if hi - lo <= eps else "gap_open"
    if (F(record["lower_exact"]), F(record["upper_exact"]), F(record["gap_exact"]), record["status"]) != (lo, hi, hi - lo, expected):
        raise ValueError("Inconsistent global bounds")
    contender = [k for k in ks if uppers[k] >= lo]
    if list(map(tuple, record["contending_allocations"])) != contender:
        raise ValueError("Inconsistent contender set")
    envelope = {}
    for bound, fields in leaf_bounds:
        if bound >= lo:
            for name, (a, b) in fields.items():
                old = envelope.get(name, (a, b))
                envelope[name] = min(old[0], a), max(old[1], b)
    if record["optimal_envelope"] != {name: list(map(str, box)) for name, box in envelope.items()}:
        raise ValueError("Inconsistent all-optima envelope")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="+", type=Path)
    for path in parser.parse_args().path:
        print(path.name, verify(json.loads(path.read_text(encoding="utf-8"))))

