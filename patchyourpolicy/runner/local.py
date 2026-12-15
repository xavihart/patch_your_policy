"""Local job runner (replaces cluster-specific queues): run a list of jobs over the GPUs of one machine, one subprocess per job,
with per-job logs, a results directory and bounded retries for crashed jobs.

    pyp-run jobs.json --gpus 0,1,2,3 --cmd "python -m my_eval --job {job_json}" --out runs/
jobs.json: [{"id": "...", ...}, ...]; {job_json} is replaced by the path of a file containing the job dict;
CUDA_VISIBLE_DEVICES is set per job. A job is done when <out>/<id>/DONE exists (written on exit code 0)."""
from __future__ import annotations

import argparse
import json
import os
import queue
import shlex
import subprocess
import threading
from pathlib import Path


def run(jobs: list[dict], gpus: list[str], cmd: str, out: str, retries: int = 1, per_gpu: int = 1) -> dict:
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    q: queue.Queue = queue.Queue()
    for j in jobs:
        if not (outp / j["id"] / "DONE").exists():
            q.put((j, 0))
    status: dict[str, str] = {}
    lock = threading.Lock()

    def worker(gpu: str):
        while True:
            try:
                j, attempt = q.get_nowait()
            except queue.Empty:
                return
            d = outp / j["id"]
            d.mkdir(exist_ok=True)
            jf = d / "job.json"
            jf.write_text(json.dumps(j))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYP_JOB_DIR=str(d))
            with open(d / f"log_{attempt}.txt", "w") as log:
                rc = subprocess.call(shlex.split(cmd.replace("{job_json}", str(jf))), stdout=log, stderr=subprocess.STDOUT, env=env)
            with lock:
                if rc == 0:
                    (d / "DONE").write_text("ok"); status[j["id"]] = "done"
                elif attempt < retries:
                    q.put((j, attempt + 1)); status[j["id"]] = "retry"
                else:
                    status[j["id"]] = f"failed rc={rc}"

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus for _ in range(per_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return status


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs"); ap.add_argument("--gpus", default="0"); ap.add_argument("--cmd", required=True)
    ap.add_argument("--out", default="runs"); ap.add_argument("--retries", type=int, default=1); ap.add_argument("--per-gpu", type=int, default=1)
    a = ap.parse_args(argv)
    st = run(json.load(open(a.jobs)), a.gpus.split(","), a.cmd, a.out, a.retries, a.per_gpu)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
