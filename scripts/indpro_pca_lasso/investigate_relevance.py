"""Reproduce the INDPRO auxiliary pool study with the local virtual environment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=range(1,6),default=2)
    parser.add_argument("--analysis-only",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT/"results"/"economic_relevance")
    args=parser.parse_args()
    if sys.prefix==sys.base_prefix:
        parser.error("Use the project venv.")
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,RELEVANCE_OUT=str(out),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",TQDM_DISABLE="1")
    def launch(script,*params,log=None):
        cmd=[sys.executable,"-B","-u",script,*map(str,params)]
        if log is None:
            subprocess.run(cmd,cwd=ROOT,env=env,check=True)
        else:
            with (out/log).open("w") as file:
                subprocess.run(cmd,cwd=ROOT,env=env,check=True,stdout=file,stderr=subprocess.STDOUT)
    if not args.analysis_only:
        if not (out/"design.json").exists():
            launch("relevance_design.py")
        if not (out/"target_design.json").exists():
            launch("target_relevance.py")
        def fits(seed):
            for option in ["relevance","target-relevance"]:
                launch("run_patchtst.py","--seed",seed,"--"+option,log=f"{option}_{seed}.log")
                print("Completed",option,"seed",seed,flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            list(workers.map(fits,range(5)))
    launch("analyze_relevance.py")
    launch("relevance_report.py")

if __name__=="__main__":
    run()
