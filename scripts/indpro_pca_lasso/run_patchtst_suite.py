"""One command to reproduce or extend the matched experiment inside a venv."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=20, metavar="N")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT/"results"/"patchtst")
    parser.add_argument("--analyze-only",action="store_true",
                        help="Use existing fits and the saved interface check")
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        parser.error("Use the project virtual environment.")
    if not 3 <= args.pairs <= 100 or not 1 <= args.workers <= 5:
        parser.error("Choose 3 to 100 pairs and 1 to 5 workers.")
    output = args.out.resolve()
    output.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ, PATCHTST_OUT=str(output), TQDM_DISABLE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    def call(script,*args,log=None):
        command = [sys.executable,"-B","-u",script,*map(str,args)]
        if log:
            with (output/log).open("w",encoding="utf-8") as stream:
                subprocess.run(command,cwd=ROOT,env=env,check=True,stdout=stream,stderr=subprocess.STDOUT)
        else:
            subprocess.run(command,cwd=ROOT,env=env,check=True)
    if not args.analyze_only:
        if not (output/"matched_design.json").exists():
            call("patchtst_design.py")
        call("run_patchtst.py","--seed",0,"--smoke",log="suite_smoke.log")
        if not (output/"interface_check.csv").is_file():
            call("verify_patchtst.py",log="suite_check.log")
        def run_seed(seed):
            call("run_patchtst.py","--seed",seed,"--pairs",args.pairs,log=f"suite_{seed}.log")
            print("Completed seed",seed,flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(run_seed,range(5)))
    call("analyze_patchtst.py","--pairs",args.pairs)
    call("check_patchtst_dates.py")
    for split in ["validation","test"]:
        call("plot_redundancy_error.py","--sweep",output,"--split",split)
    call("patchtst_report.py")

if __name__=="__main__":
    main()
