"""Run and resume certified Stage IV experiments without modifying prior stages."""
import argparse
import csv
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from fractions import Fraction
from fnmatch import fnmatchcase
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"


from model.network import Network
from optimization.certified_solver import solve
from optimization.certificate_verification import verify

BASE = Path(__file__).resolve().parent
RESULTS = BASE/"results"


def plain_json(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_record(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def write_record(path, record):
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("wb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g:
            g.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    temp.replace(path)


def run_one(work):
    item, seconds, nodes = work
    name = item["case"]
    directory = RESULTS / "certificates" / item["stage"]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name + ".json.gz")
    meta_path = directory / (name + ".status.json")
    previous = read_record(path) if path.exists() else None
    if (previous and previous["parameters"] == item["model"]
            and Fraction(previous["epsilon"]) == Fraction(item["epsilon"])
            and previous["fixed_kv"] == item.get("fixed_kv")):
        if previous.get("replay") in ("certified", "infeasible"):
            return name, "reused", previous["gap"], previous["seconds"]
    else:
        previous = None
    try:
        t0 = time.monotonic()
        model = Network(**item["model"])
        warm = previous if previous and previous.get("method") == "workload-bb" and model.plo != model.phi else None
        result = solve(model, item["epsilon"], seconds,
                       max_nodes=nodes, fixed_kv=item.get("fixed_kv"), warm=warm)
        t1 = time.monotonic()
        result["replay"] = verify(result)
        result.update(case=name, wall_s=round(t1-t0, 3),
                      replay_s=round(time.monotonic()-t1, 3), design=item)
        if previous and "gap_exact" in previous and "gap_exact" in result and Fraction(previous["gap_exact"]) < Fraction(result["gap_exact"]):
            record = previous
        else:
            record = result
        write_record(path, record)
        status = {k: record[k] for k in ("replay", "lower", "upper", "gap", "wall_s", "replay_s",
                                          "method", "nodes", "case")}
        status["last_attempt"] = {
            "time_budget_s": seconds, "nodes_budget": nodes, "status": result["replay"],
            "gap": result["gap"], "wall_s": result["wall_s"], "replay_s": result["replay_s"],
        }
        plain_json(meta_path, status)
        return name, record["replay"], record["gap"], record["wall_s"]
    except Exception as error:
        import traceback
        plain_json(directory / (name + ".error.json"),
                   {"design": item, "error": repr(error), "traceback": traceback.format_exc()})
        return name, "error", repr(error), 0


