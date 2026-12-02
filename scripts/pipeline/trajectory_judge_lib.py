#!/usr/bin/env python3
"""Shared pieces of the trajectory judge: the ground-truth view, prompts, text
cleanup and LLM calls.

`bind_defect_snapshots.py` (writes bound references), `trajectory_judge.py`
(one scoring message), `build_instance_set.py` and `admit_trajectories.py` read the
classifier's defects through the same two functions here, so "which defects the
judge sees" and "what makes an instance major" are defined exactly once:

- `annotation_view(defects)` -- the defects at the reviewed snapshot, which is
  the first reviewed snapshot: raised there (`snapshot_relation` raised_at) or
  raised later but placed there by the classifier's `present_at_first`
  (`present_at`); each with the classifier's `verdict` (supported / opposed /
  uncertain), `priority` (P0--P3) and `scope` (introduced / pre_existing /
  unclear).  A defect whose code was not in that snapshot is not shown to the
  judge at all.
- `severity(defects)` -- `major` when one of those defects is supported, P0/P1
  and not pre-existing; `minor` when supported defects exist but none is major;
  `None` when nothing was behaviour-supported at that snapshot (no supervision).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from trajectory_judgements import trial_identity  # noqa: E402

from lego_review.llm_receipts import RequestReceipts  # noqa: E402
from lego_review.pr_classifier.contract import MAJOR_PRIORITIES as _MAJOR  # noqa: E402

SCORE_PROMPT = ROOT / "prompts/trajectory_score.txt"
VERDICTS = {"supported", "opposed", "uncertain"}
#: The binding relations that put a defect in the code the agent reviewed.
AT_SNAPSHOT = {"raised_at", "present_at"}
MAJOR_PRIORITIES = {p.value for p in _MAJOR}

ADMISSION_POLICY = "trajectory_admission"
DEFECT_ADMISSION_RULE = (
    "score >= threshold and crafter_ok and shape_ok and "
    "overall_correctness in {'patch is correct', 'patch is incorrect'} and "
    "(severity == minor or "
    "(severity == major and overall_correctness == 'patch is incorrect'))"
)


def _gate_decision(gate: dict) -> str | None:
    if "overall_correctness" not in gate:
        raise ValueError(
            "Gate lacks overall_correctness; regenerate gates with "
            "gate_trajectories.py into a new directory (no LLM calls needed)"
        )
    return gate["overall_correctness"]


def defect_trainable(gate: dict) -> bool:
    """Report/format eligibility before applying the reference tier and score."""
    decision = _gate_decision(gate)
    return bool(
        gate.get("task_type") == "defect"
        and gate.get("crafter_ok") and gate.get("shape_ok")
        and decision in {"patch is correct", "patch is incorrect"}
    )


def defect_admitted(tier: str, score: int, gate: dict, threshold: int = 8) -> bool:
    """Shared admission rule; decision-bearing gates are required."""
    trainable = defect_trainable(gate)
    return bool(
        trainable and score >= threshold
        and (tier == "minor" or (
            tier == "major"
            and gate["overall_correctness"] == "patch is incorrect"
        ))
    )


def clean_admitted(gate: dict) -> bool:
    decision = _gate_decision(gate)
    return bool(
        gate.get("task_type") == "clean" and gate.get("clean_pass")
        and gate.get("crafter_ok") and gate.get("shape_ok")
        and decision == "patch is correct"
    )

MAX_TOKENS = 12000
"""Completion budget.  Reasoning tokens count against it, so a defect-rich PR can
burn the whole budget thinking and return an empty body.  At 4000 that silently
dropped 1.6% of trials -- biased towards the PRs with the most defects and
findings (5.5 vs 4.3 defects, 3.0 vs 2.5 findings)."""

MAX_BODY_CHARS = 3000
#: Strip the reviewer's priority prefix before semantic matching.
_TITLE_PREFIX = re.compile(r"^\s*\[(must_fix|nice_to_fix|P[0-3])\]\s*", re.I)
_PR_CTX = re.compile(
    r"# Pull request context\s+\*\*Title:\*\*\s*(?P<title>.*?)\s+"
    r"\*\*Description:\*\*\s*(?P<body>.*?)\s+Use the title and description only",
    re.S,
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ------------------------------------------------------------ ground truth
def at_snapshot(defect: dict) -> bool:
    return defect.get("snapshot_relation") in AT_SNAPSHOT


def annotation_view(defects: list[dict]) -> list[dict]:
    """The defects the judge works with: those at the reviewed snapshot, with
    the classifier's verdict, priority and scope.  Ids are `G<index>` over the
    binding's full list, so they stay stable when some defects are left out."""
    return [
        {
            "id": f"G{d['index']}",
            "claim": d["claim"],
            "category": d["category"],
            "verdict": d["verdict"],
            "priority": d["priority"],
            "scope": d.get("scope") or "unclear",
        }
        for d in defects
        if at_snapshot(d)
    ]


def severity(defects: list[dict]) -> str | None:
    """`major` / `minor` / None for one pull request's bound defects."""
    supported = [d for d in defects if at_snapshot(d) and d["verdict"] == "supported"]
    if any(d["priority"] in MAJOR_PRIORITIES and d.get("scope") != "pre_existing"
           for d in supported):
        return "major"
    return "minor" if supported else None


# ------------------------------------------------------------------ trials
def crafter_ok(row: dict) -> bool:
    """Whether the crafter exported the trial: the `crafter_ok` column when the
    shard has one, else non-empty `messages` (the two agree on every source
    row; a release shard carries only the latter)."""
    if "crafter_ok" in row:
        return bool(row["crafter_ok"])
    m = row.get("messages")
    return bool(m) and m not in ("[]", "null")


def load_trials(traj_dir: Path, slugs: set[str]) -> dict[str, dict]:
    """trial_id -> trial with findings and the PR context parsed from the task text."""
    import pyarrow.parquet as pq

    cols = [
        "instance_id",
        "trial_id",
        "repo",
        "pr_number",
        "task_type",
        "review",
        "review_status",
        "crafter_ok",
        "messages", "tools",
        "base_commit", "review_commit", "source_row_sha256",
        "task_manifest_sha256", "reference_bundle_sha256",
    ]
    out: dict[str, dict] = {}
    for shard in sorted(traj_dir.rglob("*.parquet")):
        # a release shard has no `crafter_ok` column: it is derived from
        # `messages` (identical on every source row -- a trial the crafter
        # could not export has no messages)
        present = set(pq.read_schema(shard).names)
        table = pq.read_table(shard, columns=[c for c in cols if c in present])
        ids = table.column("instance_id").to_pylist()
        keep = [i for i, s in enumerate(ids) if s in slugs]
        if not keep:
            continue
        for r in table.take(keep).to_pylist():
            try:
                review = (
                    json.loads(r["review"])
                    if isinstance(r["review"], str)
                    else (r["review"] or {})
                )
            except json.JSONDecodeError:
                review = None
            findings = (review or {}).get("findings") or []
            title, body = "", ""
            try:
                for m in json.loads(r["messages"])[:3]:
                    c = m.get("content")
                    c = c if isinstance(c, str) else json.dumps(c)
                    hit = _PR_CTX.search(c)
                    if hit:
                        title, body = (
                            hit.group("title").strip(),
                            hit.group("body").strip(),
                        )
                        break
            except Exception:  # noqa: BLE001
                pass
            if r["trial_id"] in out:
                raise ValueError(f"Duplicate trajectory trial: {r['trial_id']}")
            out[r["trial_id"]] = {
                "trial_sha256": trial_identity(r),
                "slug": r["instance_id"],
                "repo": r["repo"],
                "number": r["pr_number"],
                "task_type": r["task_type"],
                "review_status": r.get("review_status"),
                "crafter_ok": crafter_ok(r),
                "review_parsed": review is not None,
                "overall": (review or {}).get("overall_correctness"),
                "findings": findings if isinstance(findings, list) else [],
                "title": title,
                "body": body,
                **{k: r.get(k) for k in ("base_commit", "review_commit",
                   "source_row_sha256", "task_manifest_sha256",
                   "reference_bundle_sha256")},
            }
    return out


# -------------------------------------------------------------------- text
def clean(s: str | None) -> str:
    s = s or ""
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"<img[^>]*>", "", s)
    s = re.sub(r"<a\s[^>]*>|</a>", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    if len(s) > MAX_BODY_CHARS:
        s = s[:MAX_BODY_CHARS] + " […]"
    return s


# ----------------------------------------------------------------- prompts
def defects_block(ann: list[dict]) -> str:
    """The ground truth as the judge sees it: id, category, the classifier's
    priority / scope / verdict, and the claim."""
    return "\n\n".join(
        f"[{a['id']}] category: {a['category']} · priority: {a['priority']} · "
        f"scope: {a['scope']} · verdict: {a['verdict']}\n{clean(a['claim'])}"
        for a in ann)


def findings_block(trial: dict) -> str:
    parts = []
    for j, f in enumerate(trial["findings"]):
        loc = f.get("code_location") or {}
        path = str(loc.get("absolute_file_path") or "").replace("/workspace/", "", 1)
        lr = loc.get("line_range") or {}
        where = f"{path}:{lr.get('start')}-{lr.get('end')}" if path else "(no location)"
        title = _TITLE_PREFIX.sub("", str(f.get("title") or ""))
        parts.append(f"[F{j}] {where}\n{clean(title)}\n{clean(f.get('body'))}")
    return "\n\n".join(parts) or "(no findings)"


def score_prompt(template: str, trial: dict, ann: list[dict]) -> str:
    """The judge's one message: pull request, defects, findings, rules."""
    return template.format(repo=trial["repo"], number=trial["number"],
                           title=clean(trial["title"]),
                           body=clean(trial["body"]) or "(none)",
                           defects_block=defects_block(ann),
                           findings_block=findings_block(trial))


def json_obj(raw: str) -> dict | None:
    if not raw or raw.startswith("__ERROR__"):
        return None
    i = raw.find("{")
    if i < 0:
        return None
    try:
        o, _ = json.JSONDecoder().raw_decode(raw[i:])
    except Exception:  # noqa: BLE001
        return None
    return o if isinstance(o, dict) else None


def parse_score(raw: str, gids: set[str], nf: int) -> tuple[dict | None, str | None]:
    """The score turn's JSON: matches (g, f, why), score 0-10, score_reason."""
    o = json_obj(raw)
    if o is None:
        return None, (raw[:200] if raw.startswith("__ERROR__") else "no_json")
    matches = []
    fids = {f"F{j}" for j in range(nf)}
    for m in o.get("matches") or []:
        if not isinstance(m, dict):
            return None, "match_shape"
        # "For every G, list the findings ..." makes the model sometimes emit a
        # row for a G it matched nothing to (f null or empty): that is a
        # statement of no match, not an id error.
        if m.get("g") in (None, "", []) or m.get("f") in (None, "", []):
            continue
        # The prompt allows one G to match several F and vice versa, so the model
        # sometimes packs that into one row with a list on either side.  Expand it.
        gs = m["g"] if isinstance(m.get("g"), list) else [m.get("g")]
        fs = m["f"] if isinstance(m.get("f"), list) else [m.get("f")]
        if any(not isinstance(x, str) or x not in gids for x in gs):
            return None, "match_bad_id"
        if any(not isinstance(x, str) or x not in fids for x in fs):
            return None, "match_bad_id"
        why = str(m.get("why") or "")[:400]
        for g in gs:
            for f in fs:
                matches.append({"g": g, "f": f, "why": why})
    score = o.get("score")
    if isinstance(score, float) and score.is_integer():
        score = int(score)
    if not (isinstance(score, int) and 0 <= score <= 10):
        return None, "score_bad"
    return {"matches": matches, "score": score,
            "score_reason": str(o.get("score_reason") or "")[:600]}, None


# --------------------------------------------------------------- LLM calls
def call(base: str, key: str, model: str, txt: str, retries: int = 5,
         temperature: float = 0.0, max_tokens: int = MAX_TOKENS,
         receipts: RequestReceipts | None = None) -> tuple[str, dict]:
    return call_messages(base, key, model, [{"role": "user", "content": txt}],
                         retries=retries, temperature=temperature,
                         max_tokens=max_tokens, receipts=receipts)


def call_messages(base: str, key: str, model: str, messages: list[dict],
                  retries: int = 5, temperature: float = 0.0,
                  max_tokens: int = MAX_TOKENS,
                  receipts: RequestReceipts | None = None) -> tuple[str, dict]:
    """Chat completion over a full message list."""
    body = json.dumps({"model": model, "temperature": temperature,
                       "max_tokens": max_tokens, "messages": messages}).encode()
    for a in range(retries):
        attempt = receipts.start(body, model=model, retry_index=a) if receipts else None
        data, status, error = None, None, None
        try:
            req = urllib.request.Request(
                f"{base}/chat/completions", data=body,
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json",
                         "User-Agent": "curl/8.5.0"})
            response = urllib.request.urlopen(req, timeout=300)
            status = getattr(response, "status", None)
            data = json.load(response)
            result = (data["choices"][0]["message"].get("content") or "",
                      data.get("usage") or {})
        except Exception as e:  # noqa: BLE001
            error = e
            status = getattr(e, "code", status)
        except BaseException as e:
            error = e
            raise
        finally:
            if receipts:
                receipts.finish(attempt, response=data, status_code=status,
                                error=error)
        if error is None:
            return result
        if a == retries - 1:
            return f"__ERROR__{type(error).__name__}: {error}"[:300], {}
        time.sleep(2 * (a + 1))
    return "__ERROR__exhausted", {}
