#!/usr/bin/env python3
"""Trajectory judge: one call per trial against the snapshot-bound ground truth.

The judge answers one question per trial: did this review find the defects that
the pull request's own history supports, at the snapshot the agent reviewed?
It works from text only.  One message (`prompts/trajectory_score.txt`) carries
the pull request's title and body, the classifier's defects at the reviewed
snapshot -- claim, priority, scope, verdict (supported / opposed / uncertain)
-- and the review's findings; the model matches findings to defects and
returns one 0--10 score with a one-sentence reason.  Priority and scope are the
classifier's and are never re-rated.

Only defects bound to the reviewed snapshot are shown (`annotation_view`); the
instance's `severity` (major / minor) travels with every judgement row so the
admission step can apply its tier-specific rule together with the deterministic
report gates. Both major and minor scores are retained.

Output: `<output-dir>/judgements.jsonl` (per trial, resumable) and
`<output-dir>/manifest.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_rollout_reference_inputs import load_bundle, validate_trial  # noqa: E402
from trajectory_judge_lib import (  # noqa: E402
    MAX_TOKENS,
    ROOT,
    SCORE_PROMPT,
    RequestReceipts,
    call,
    load_trials,
    parse_score,
    score_prompt,
    sha,
)
from trajectory_judgements import (  # noqa: E402
    digest,
    request_identity,
    select_outcomes,
    selection_path,
    write_selection,
)


def git_sha() -> str | None:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--traj-dir", type=Path, required=True)
    ap.add_argument("--reference-inputs", type=Path, required=True,
                    help="Prepared host annotation bundle")
    ap.add_argument("--slugs", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--score-prompt", type=Path, default=SCORE_PROMPT,
                    help="the prompt (frozen default: prompts/trajectory_score.txt)")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--api-base", default=os.environ.get("OPENAI_BASE_URL"))
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                    help="completion budget; reasoning tokens count against it")
    args = ap.parse_args()
    key = os.environ.get("OPENAI_API_KEY")
    if not args.api_base or not key:
        raise SystemExit("OPENAI_BASE_URL / OPENAI_API_KEY must be set")
    tpl = args.score_prompt.read_text(encoding="utf-8")

    references, bundle_sha = load_bundle(args.reference_inputs)
    annotations = {s: r["annotation"] for s, r in references.items()
                   if r["task_type"] == "defect"}
    tiers = {s: r["severity"] for s, r in references.items()}
    slugs = {s for s, ann in annotations.items() if ann}
    if args.slugs:
        slugs &= set(json.loads(args.slugs.read_text())["slugs"])
    trials = {t: v for t, v in load_trials(args.traj_dir, slugs).items()
              if v["task_type"] == "defect"}
    for trial in trials.values():
        ref = validate_trial(trial, references)
        # The host bundle is the source of PR context, including failed exports.
        trial["title"], trial["body"] = ref["title"], ref["body"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Reuse only the same message, model, endpoint and token budget. Keep the
    # append-only journal, but bind downstream consumers to this run's selection.
    def message(tid: str) -> str:
        t = trials[tid]
        return score_prompt(tpl, t, annotations[t["slug"]])

    inputs = {tid: sha(message(tid)) for tid in trials}
    requests = {tid: request_identity(value, args.model, args.api_base,
                                      args.max_tokens)
                for tid, value in inputs.items()}
    out_path = args.output_dir / "judgements.jsonl"
    done: dict[str, dict] = {}
    stale = 0
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r["trial_id"] not in inputs:
                    continue
                if r.get("request_sha256") == requests[r["trial_id"]]:
                    if r.get("result") is None:
                        done.pop(r["trial_id"], None)
                    else:
                        done[r["trial_id"]] = r
                else:
                    stale += 1
    todo = [t for t in trials if t not in done]
    # Invalidate an earlier selection before making any new calls. Interrupted
    # runs cannot be consumed as if the preceding run's scores were current.
    write_selection(out_path, requests, complete=False)
    print(f"{len({v['slug'] for v in trials.values()})} PRs, {len(trials)} trials, "
          f"{len(todo)} to score ({stale} earlier rows have a different input "
          f"and are re-scored)", file=sys.stderr)

    def score(tid: str) -> dict:
        t = trials[tid]
        ann = annotations[t["slug"]]
        msg = score_prompt(tpl, t, ann)
        row = {"trial_id": tid, "slug": t["slug"], "n_findings": len(t["findings"]),
               "trial_sha256": t["trial_sha256"],
               "n_defects": len(ann), "severity": tiers[t["slug"]],
               "model": args.model, "prompt_sha256": sha(tpl),
               "input_sha256": sha(msg), "request_sha256": requests[tid]}
        raw, usage = call(args.api_base, key, args.model, msg,
                          max_tokens=args.max_tokens,
                          receipts=RequestReceipts(
                              args.output_dir / "requests.jsonl",
                              source="trajectory_judge_http", trial_id=tid,
                              request_sha256=requests[tid]))
        res, err = parse_score(raw, {a["id"] for a in ann}, len(t["findings"]))
        row.update(result=res, error=err, usage=usage)
        if res is None:
            row["raw"] = raw[:4000]
        return row

    n_err = 0
    with out_path.open("a", encoding="utf-8") as fh, \
            ThreadPoolExecutor(args.workers) as ex:
        # A report or provenance change may leave the exact scoring request
        # unchanged. Rebind that verified cached score without a new model call.
        for tid, cached in done.items():
            if cached.get("trial_sha256") != trials[tid]["trial_sha256"]:
                fh.write(json.dumps({**cached,
                    "trial_sha256": trials[tid]["trial_sha256"]}) + "\n")
        futs = {ex.submit(score, t): t for t in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001
                row = {"trial_id": futs[fut], "slug": trials[futs[fut]]["slug"],
                       "trial_sha256": trials[futs[fut]]["trial_sha256"],
                       "input_sha256": inputs[futs[fut]],
                       "request_sha256": requests[futs[fut]], "model": args.model,
                       "prompt_sha256": sha(tpl),
                       "result": None, "error": f"{type(e).__name__}: {e}"[:300]}
            n_err += row.get("result") is None
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if k % 50 == 0 or k == len(todo):
                fh.flush()
                print(f"  {k}/{len(todo)} err={n_err} {time.time() - t0:.0f}s",
                      file=sys.stderr)

    write_selection(out_path, requests, complete=True)
    current = select_outcomes(
        [json.loads(line) for line in out_path.read_text().splitlines()
         if line.strip()],
        requests,
    )
    ok = {tid: row for tid, row in current.items() if row.get("result") is not None}
    shown = [a for s in {v["slug"] for v in trials.values()} for a in annotations[s]]
    receipt_path = args.output_dir / "requests.jsonl"

    def usage_total(name):
        values = [(row.get("usage") or {}).get(name) for row in ok.values()]
        return (sum(values) if all(isinstance(v, (int, float)) and
                                  not isinstance(v, bool) for v in values) else None)

    manifest = {
        "schema_version": "trajectory_judge",
        "judgement_selection": str(selection_path(out_path)),
        "judgement_selection_sha256": digest(selection_path(out_path).read_bytes()),
        "git_sha": git_sha(),
        "traj_dir": str(args.traj_dir),
        "reference_inputs": str(args.reference_inputs),
        "reference_bundle_sha256": bundle_sha,
        "slugs_file": str(args.slugs) if args.slugs else None,
        "score_prompt": str(args.score_prompt), "score_prompt_sha256": sha(tpl),
        "model": args.model, "max_tokens": args.max_tokens, "temperature": 0.0,
        "prs": len({v["slug"] for v in trials.values()}),
        "trials": len(trials), "judged_ok": len(ok),
        "judged_failed": len(trials) - len(ok),
        "usage_scope": "selected_successful_judgements",
        "usage": {name: usage_total(name)
                  for name in ("prompt_tokens", "completion_tokens")},
        "request_receipts": {
            "path": str(receipt_path),
            "sha256": digest(receipt_path.read_bytes())
            if receipt_path.exists() else None,
        },
        "summary": {
            "priority": dict(sorted(Counter(a["priority"] for a in shown).items())),
            "verdict": dict(sorted(Counter(a["verdict"] for a in shown).items())),
            "severity": dict(sorted(Counter(str(r["severity"])
                                            for r in ok.values()).items())),
            "score": dict(sorted(Counter(str(r["result"]["score"])
                                         for r in ok.values()).items())),
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    manifest_tmp = args.output_dir / "manifest.json.tmp"
    manifest_tmp.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest_tmp.replace(args.output_dir / "manifest.json")
    print(json.dumps(manifest["summary"], indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
