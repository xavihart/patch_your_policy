"""H1 of the harness: label every failed rollout with an LLM (8 key frames + checker summary), then merge the free-form labels
into at most 6 canonical failure modes per task.

    pyp-discover label  --rollouts rollouts.json --out labels.json [--workers 8]
    pyp-discover merge  --labels labels.json --out canon.json
rollouts.json: [{"task": "storage", "id": "...", "video": "path/to/head_cam.mp4", "extra": "checker summary text"}, ...]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from .llm import last_json, llm
from .prompts import CANON_PROMPT, CLASSES, LABEL_PROMPT, TASK_DESC


def key_frames(video: str, n: int = 8, width: int = 448) -> list[str]:
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video],
                               capture_output=True, text=True).stdout or 0)
    tmp = tempfile.mkdtemp(prefix="pyp_frames_")
    out = []
    for k in range(n):
        p = os.path.join(tmp, f"f{k}.jpg")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, dur * (k + 0.5) / n):.2f}", "-i", video,
                        "-frames:v", "1", "-vf", f"scale={width}:-2", p])
        if os.path.exists(p):
            out.append(p)
    return out


def label_one(r: dict) -> dict:
    imgs = key_frames(r["video"])
    if not imgs:
        return dict(r, error="no frames")
    prompt = LABEL_PROMPT.format(task=TASK_DESC.get(r["task"], r["task"]), imgs=", ".join(imgs), extra=r.get("extra", ""),
                                 classes=CLASSES)
    try:
        return dict(r, **last_json(llm(prompt, timeout=600)))
    except Exception as e:  # keep going; the episode is reported as unlabeled
        return dict(r, error=str(e)[:200])


def merge(labels: list[dict]) -> dict:
    by_task = defaultdict(list)
    for i, x in enumerate(labels):
        if "class" in x:
            by_task[x["task"]].append((i, x))
    canon = {}
    for task, items in by_task.items():
        lines = "\n".join(f"{i} | {x['failure_mode']} | {x['class']} | {x.get('description', '')[:160]}" for i, x in items)
        canon[task] = last_json(llm(CANON_PROMPT.format(task=task, lines=lines)))
    return canon


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("label"); a.add_argument("--rollouts", required=True); a.add_argument("--out", required=True)
    a.add_argument("--workers", type=int, default=8)
    b = sub.add_parser("merge"); b.add_argument("--labels", required=True); b.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "label":
        rollouts = json.load(open(args.rollouts))
        with ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(label_one, rollouts))
        json.dump(res, open(args.out, "w"), indent=1)
        print("labeled", sum("class" in r for r in res), "/", len(res))
    else:
        json.dump(merge(json.load(open(args.labels))), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
