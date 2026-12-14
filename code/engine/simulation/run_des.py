"""Build, run and summarize independent FCFS simulations on certified policies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from fractions import Fraction as F
import hashlib
import math
from pathlib import Path
import statistics
import subprocess

from scipy.stats import t

from experiments.metrics import evidence
from model.network import Network
from run_stage4 import BASE, RESULTS, plain_json, read_record

DIR=RESULTS/"des"


def inputs(spec, rep):
    e, model=spec["metrics"], Network(**spec["parameters"])
    av,d1,d2,af,de,ae = model.routing
    key=f"Stage4-DES-20261211-{spec['case']}-{rep}"
    if spec.get("extension"):
        key+=f"-extension-{spec['extension']}"
    seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"little")
    a=[seed,spec["warmup"],spec["days"],e["kv"],e["kf"],*map(float,model.nu),e["pv"],e["pf"],
       *map(float,model.demand),e["xv"],e["xf"],e["xE"],int(rep==1),
       *map(float,(av,d1,d2,af,de,ae))]
    return seed, " ".join(map(str,a))+"\n"


def run(task):
    spec, rep, exe = task
    dest=DIR/"replications"/f"{spec['case']}-{rep:03}.csv"
    seed, text=inputs(spec,rep)
    if not dest.exists():
        p=subprocess.run([str(exe)],input=text, text=True,capture_output=True,check=True)
        dest.write_text(f"{seed},{p.stdout.strip()}\n",encoding="utf-8")
        if rep==1:
            (DIR/"replications"/f"{spec['case']}-trace.tsv").write_text(
                "id\tentrance\tstate_at_arrival_start_finish\tvisits_v\tvisits_f\twait_days\tservice_days\n"+p.stderr,
                encoding="utf-8")
    return spec["case"],rep


def records(scenario, reps):
    e=scenario["metrics"]
    days=scenario["days"]
    reference=dict(completion=e["X"],same_visits=e["same_visits"],cross_visits=e["cross_visits"])
    for pool in ("v","f"):
        for a,b in (("arrival_rate","load"),("util","util"),("wait_min","wait"),("sojourn_min","sojourn")):
            suffix="_min" if a.endswith("_min") else ""
            if e[f"load_{pool}"]>1e-9 or a in ("arrival_rate","util"):
                reference[f"{a}_{pool}"]=e[f"{b}_{pool}{suffix}"]
    for j,name in enumerate(("v","f","E","all")):
        n=(e["xv"],e["xf"],e["xE"],e["X"])[j]
        if n>1e-8:
            prefix="all" if name=="all" else "path_"+name
            for field in ("visits_v","visits_f","wait_min","sojourn_min","fee"):
                reference[f"{name}_{field}"]=e[f"{prefix}_{field}"]
    for rep in range(1,reps+1):
        raw=(DIR/"replications"/f"{scenario['case']}-{rep:03}.csv").read_text(encoding="utf-8").strip().split(",")
        seed=raw[0]
        potential,n,exits,same,cross=map(int, raw[1:6])
        row=dict(case=scenario["case"], replication=rep, seed=seed, warmup=scenario["warmup"],
                 observation=days, potential_count=potential, entry_cohort=n, exit_count=exits,
                 same_count=same, cross_count=cross,
                 completion=exits/days,same_visits=same/days,cross_visits=cross/days)
        for j,pool in enumerate(("v","f")):
            count,w,s,busy=map(float,raw[6+j*4:10+j*4])
            row[f"count_{pool}"]=int(count)
            row[f"arrival_rate_{pool}"]=count/days
            row[f"util_{pool}"]=busy/(days*e[f"k{pool}"])
            row[f"wait_min_{pool}"]=480*w/count if count else None
            row[f"sojourn_min_{pool}"]=480*(w+s)/count if count else None
        for j,name in enumerate(("v","f","E","all")):
            count,nv,nf,w,s,p=map(float,raw[14+j*6:20+j*6])
            row[f"{name}_count"]=int(count)
            for k,v in zip(("visits_v","visits_f","wait_min","sojourn_min","fee"),(nv,nf,480*w,480*(w+s),p)):
                row[f"{name}_{k}"]=v/count if count else None
        yield row, reference


def summarize(scenarios,reps):
    rep_rows,summary=[],[]
    for scenario in scenarios:
        rows, refs=zip(*records(scenario,reps))
        rep_rows.extend(rows)
        for key,value in refs[0].items():
            x=[row[key] for row in rows if row[key] is not None]
            if len(x)<2:
                continue
            mean=statistics.mean(x)
            se=statistics.stdev(x)/math.sqrt(len(x))
            q=float(t.ppf(.975,len(x)-1))*se
            if key in ("completion","same_visits","cross_visits"):
                count_field={"completion":"exit_count","same_visits":"same_count","cross_visits":"cross_count"}
                n=sum(row[count_field[key]] for row in rows)
            elif key.split("_")[0] in ("v","f","E","all"):
                n=sum(row[key.split("_")[0]+"_count"] for row in rows)
            else:
                n=sum(row["count_"+key[-1]] for row in rows)
            summary.append(dict(case=scenario["case"],metric=key,reference=value,mean=mean,se=se,
                                low95=mean-q,high95=mean+q,absolute_error=abs(mean-value),
                                relative_error=(abs(mean-value)/abs(value) if value else None),
                                contains_reference=mean-q-1e-10<=value<=mean+q+1e-10,repetitions=len(x),n=n))
    for name,data in (("replications",rep_rows),("comparison",summary)):
        with (DIR/f"{name}.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(f"scenarios={len(scenarios)} reps={len(rep_rows)} tests={len(summary)} within95={sum(s['contains_reference'] for s in summary)}")


