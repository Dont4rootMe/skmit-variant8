#!/usr/bin/env python3
import json, os, socket, subprocess, sys, time
from pathlib import Path

stage = sys.argv[1]
dest = Path("received/v8_mpi_gpu")
host = socket.gethostname()
job = os.environ.get("LSB_JOBID", "local")
env = dict(os.environ)
env.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND="close", OMP_PLACES="cores")
cpu = [("seq",1,1), ("omp",1,20), ("mpi",20,1), ("hybrid",20,8)]
gpu = [("mpi_cuda",1,1), ("mpi_cuda",2,1)]
def save(path, data):
    with path.open("w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")

def run(config,m,n,k=0,rep=1,role="benchmark",test=False):
    mode,p,t = config
    name = "%s_%s_%dx%d_p%d_t%d_k%d%s_r%d" % (role,mode,m,n,p,t,k,"_test" if test else "",rep)
    d = dest/"raw"/name
    if (d/"metadata.json").exists():
        with (d/"metadata.json").open() as f:
            if json.load(f)["returncode"] == 0 and (d/"result.json").exists():
                return
    os.makedirs(str(d),exist_ok=True)
    env.update(OMP_NUM_THREADS=str(t), OMP_PLACES="threads" if mode=="hybrid" else "cores")
    cmd = ["bin/solver_"+mode,"--M",str(m),"--N",str(n),"--delta","1e-8","--output",str(d/"result.json")]
    if k:
        cmd += ["--steps",str(k)]
    if test:
        cmd += ["--test-manufactured"]
    if role=="check":
        cmd += ["--solution",str(d/"solution.csv")]
    if mode == "mpi_cuda":
        env["OMPI_MCA_opal_cuda_support"]="false"
        cmd = ["bash","manual/gpu_rank.sh"] + cmd
    else:
        env.pop("OMPI_MCA_opal_cuda_support",None)
    if mode in ("mpi","hybrid","mpi_cuda"):
        cmd = ["mpirun","-np",str(p),"--map-by","ppr:%d:node"%p,"--bind-to","core","--report-bindings",
               "-x","OMP_NUM_THREADS","-x","OMP_PLACES","-x","OMP_PROC_BIND","-x","OMP_DYNAMIC"]+cmd
    meta = dict(case_id=name,role=role,repeat=rep,command=cmd,host=host,job_id=job,
                omp_places=env["OMP_PLACES"],omp_bind=env["OMP_PROC_BIND"],started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
    print("START",name,flush=True)
    with (d/"stdout.log").open("w") as out, (d/"stderr.log").open("w") as err:
        start=time.monotonic()
        rc=subprocess.call(cmd,env=env,stdout=out,stderr=err)
        meta.update(wall_seconds=time.monotonic()-start,returncode=rc)
    save(d/"metadata.json",meta)
    if rc!=0:
        raise RuntimeError("failed "+name)
    with (d/"result.json").open() as f:
        res=json.load(f)
    if not (res["mode"]==mode and res["ranks"]==p and res["threads"]==t and
            res["steps_requested"]==k and (res["iterations"]==k if k else res["converged"])):
        raise ValueError("configuration mismatch "+name)
    print("DONE", name, res["solve_seconds"], meta["wall_seconds"], flush=True)

if stage not in ("cpu","gpu","all"):
    raise ValueError(stage)
for m,n,test in [(80,80,False),(81,121,False),(9,11,False),(80,80,True)]:
    group = cpu if m==80 and not test else cpu[:1]
    if stage!="gpu":
        for c in group:
            run(c,m,n,role="check",test=test)
    if stage!="cpu":
        for c in gpu:
            run(c,m,n,role="check",test=test)
for m,n,k in [(800,1200,0),(12600,18900,24),(17820,26730,16)]:
    group = ([] if stage=="gpu" else cpu) + ([] if stage=="cpu" else gpu[1:] if m==17820 else gpu)
    for rep in range(1,4):
        for c in group[rep-1:]+group[:rep-1]:
            if k and c[0]=="seq" and rep>1:
                continue
            if k and c[0] in ("omp","mpi","hybrid") and rep>2:
                continue
            run(c,m,n,k,rep)
print("COMPLETE",stage,flush=True)
