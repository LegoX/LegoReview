#!/usr/bin/env python3
"""Score converted conversations and export LLaMA-Factory training records."""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party"))
sys.path.insert(0, str(ROOT / "scripts/pipeline"))

from legoflow_trace_crafter.rule_score import (  # noqa: E402
    _count_tool_call_errors,
    detect_scaffold,
    print_score_summary,
    print_tool_call_error_summary,
    score_record,
)
from legoflow_trace_crafter.utils import (  # noqa: E402
    DEFAULT_TOKENIZER_NAME,
    _restore_tool_arguments_for_lf,
    expand_im_compat_fields,
    get_record_think_mode,
    to_im_v2_record,
)

_TOKENIZER = None
_TOKENIZER_NAME = DEFAULT_TOKENIZER_NAME
_LOCAL_FILES_ONLY = True


def _count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    n = 0
    with path.open("rb") as f:
        for _ in f:
            n += 1
    return n


def _empty_tool_acc() -> dict[str, Any]:
    return {
        "total_tool_calls": 0,
        "error_tool_calls": 0,
        "trajectories_with_tool_calls": 0,
        "trajectories_with_error": 0,
        "by_scaffold": {},
    }


def _add_tool_errors(acc: dict[str, Any], record: dict[str, Any]) -> None:
    scaffold = detect_scaffold(record)
    total, errors = _count_tool_call_errors(record, scaffold)
    if total == 0:
        return
    acc["total_tool_calls"] += total
    acc["error_tool_calls"] += errors
    acc["trajectories_with_tool_calls"] += 1
    if errors > 0:
        acc["trajectories_with_error"] += 1
    bucket = acc["by_scaffold"].setdefault(
        scaffold,
        {
            "total_tool_calls": 0,
            "error_tool_calls": 0,
            "trajectories_with_tool_calls": 0,
            "trajectories_with_error": 0,
        },
    )
    bucket["total_tool_calls"] += total
    bucket["error_tool_calls"] += errors
    bucket["trajectories_with_tool_calls"] += 1
    if errors > 0:
        bucket["trajectories_with_error"] += 1


def _finalize_tool_acc(acc: dict[str, Any]) -> dict[str, Any]:
    tot = acc["total_tool_calls"]
    tr = acc["trajectories_with_tool_calls"]
    acc["error_rate"] = round(acc["error_tool_calls"] / tot, 6) if tot else 0.0
    acc["trajectory_error_rate"] = (
        round(acc["trajectories_with_error"] / tr, 6) if tr else 0.0
    )
    for bucket in acc["by_scaffold"].values():
        bt = bucket["total_tool_calls"]
        btr = bucket["trajectories_with_tool_calls"]
        bucket["error_rate"] = round(bucket["error_tool_calls"] / bt, 6) if bt else 0.0
        bucket["trajectory_error_rate"] = (
            round(bucket["trajectories_with_error"] / btr, 6) if btr else 0.0
        )
    return acc


def _score_one(record: dict[str, Any]) -> dict[str, Any]:
    if record.get("_agent_type") == "subagent":
        record["_score"] = None
        return record
    record["_score"] = score_record(record)
    return record


def run_score(
    im_path: Path,
    scores_path: Path,
    im_v2_path: Path,
    summary_path: Path,
    *,
    resume: bool,
    limit: int | None,
) -> None:
    skip = _count_lines(scores_path) if resume else 0
    if skip and _count_lines(im_v2_path) != skip:
        raise SystemExit(
            f"resume 不一致: {scores_path.name}={skip} 行, "
            f"{im_v2_path.name}={_count_lines(im_v2_path)} 行。删掉后重跑。"
        )
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    im_v2_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_for_summary: list[dict[str, Any]] = []
    tool_acc = _empty_tool_acc()
    n_ok = n_fail = 0
    n_new = 0

    if skip:
        print(f"score resume: 已完成 {skip}", flush=True)
        if scores_path.is_file():
            with scores_path.open() as f:
                for line in f:
                    rec = json.loads(line)
                    dummy_for_summary.append({"_score": rec.get("_score")})

    mode_s = "a" if skip else "w"
    mode_v = "a" if skip else "w"
    with im_path.open() as src, scores_path.open(mode_s) as sf, im_v2_path.open(
        mode_v
    ) as vf:
        for i, line in enumerate(src):
            if i < skip:
                continue
            if limit is not None and (i - skip) >= limit:
                break
            rec = json.loads(line)
            try:
                rec = _score_one(rec)
            except Exception as e:  # noqa: BLE001
                n_fail += 1
                print(
                    f"  score fail {rec.get('_trial_name')}: {type(e).__name__}: {e}",
                    flush=True,
                )
                rec["_score"] = None
            _add_tool_errors(tool_acc, rec)
            dummy_for_summary.append({"_score": rec.get("_score")})
            sf.write(
                json.dumps(
                    {
                        "_trial_name": rec.get("_trial_name"),
                        "_instance_id": rec.get("_instance_id"),
                        "_score": rec.get("_score"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            vf.write(json.dumps(to_im_v2_record(rec), ensure_ascii=False) + "\n")
            n_ok += 1
            n_new += 1
            if n_new % 50 == 0:
                sf.flush()
                vf.flush()
                cs = (rec.get("_score") or {}).get("composite_score")
                print(f"  scored {skip + n_new}  last_cs={cs}", flush=True)

    tool_acc = _finalize_tool_acc(tool_acc)
    print_score_summary(dummy_for_summary)
    print_tool_call_error_summary(tool_acc)
    summary = {
        "n_input_seen": skip + n_new,
        "n_new": n_new,
        "n_ok": n_ok,
        "n_fail": n_fail,
        "n_scores": _count_lines(scores_path),
        "n_im_v2": _count_lines(im_v2_path),
        "tool_call_errors": tool_acc,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def _init_tokenizer(name: str, local_only: bool) -> None:
    global _TOKENIZER
    from transformers import AutoTokenizer

    _TOKENIZER = AutoTokenizer.from_pretrained(name, local_files_only=local_only)

def _lf_from_item(item: dict[str, Any]) -> tuple[dict[str, Any], str, int]:
    text = _TOKENIZER.apply_chat_template(
        _restore_tool_arguments_for_lf(item["messages"]),
        tools=item.get("tools") or [],
        tokenize=False,
        add_generation_prompt=False,
    )
    messages: list[dict[str, str]] = []
    think_mode_fast = get_record_think_mode(item) == "fast"
    for turn in text.split("<|im_end|>"):
        turn_str = turn.strip()
        if not turn_str:
            continue
        header, _, content = turn_str.partition("\n")
        if not header.startswith("<|im_start|>"):
            continue
        role = header.split("<|im_start|>")[-1]
        if not role:
            continue
        if think_mode_fast and "</think>" in content:
            content = content.split("</think>", 1)[-1].strip()
        messages.append({"role": role, "content": content})
    n_turn = sum(1 for m in messages if m["role"] == "assistant")
    lf_record: dict[str, Any] = {"messages": messages}
    for key in (
        "_score",
        "_instance_id",
        "_trial_name",
        "_agent_type",
        "_gen_params",
        "_usage",
        "_instance_metadata",
        "_batch",
        "_source_job",
    ):
        if key in item:
            lf_record[key] = item[key]
    return lf_record, text, n_turn


def _token_len(text: str) -> int:
    encoded = _TOKENIZER(
        text,
        add_special_tokens=False,
        return_length=True,
        padding=False,
        truncation=False,
    )
    length = encoded["length"]
    return int(length[0] if isinstance(length, list) else length)


def _lf_worker(payload: tuple[str, str | None]) -> dict[str, Any]:
    line, score_json = payload
    rec = json.loads(line)
    if score_json is not None:
        rec["_score"] = json.loads(score_json)
    item = expand_im_compat_fields(rec)
    try:
        lf_record, text, n_turn = _lf_from_item(item)
        n_tok = _token_len(text)
        return {
            "ok": True,
            "lf": lf_record,
            "n_turn": n_turn,
            "n_tok": n_tok,
            "trial": rec.get("_trial_name"),
        }
    except Exception as e:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "trial": rec.get("_trial_name"),
        }


def _iter_lf_payloads(
    im_path: Path,
    scores_by_trial: dict[str, Any],
    skip: int,
    limit: int | None,
):
    n = 0
    with im_path.open() as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            if limit is not None and n >= limit:
                break
            rec_head = json.loads(line)
            trial = rec_head.get("_trial_name")
            score = scores_by_trial.get(trial)
            score_json = (
                json.dumps(score, ensure_ascii=False)
                if trial in scores_by_trial
                else None
            )
            yield (line, score_json)
            n += 1


def run_lf(
    im_path: Path,
    scores_path: Path,
    lf_jsonl_path: Path,
    lf_json_path: Path,
    stats_path: Path,
    *,
    tokenizer_name: str,
    local_files_only: bool,
    resume: bool,
    limit: int | None,
    workers: int,
) -> None:
    if not scores_path.is_file():
        raise SystemExit(f"缺少 {scores_path}，先跑 --step score")

    scores_by_trial: dict[str, Any] = {}
    with scores_path.open() as f:
        for line in f:
            rec = json.loads(line)
            name = rec.get("_trial_name")
            if name:
                scores_by_trial[name] = rec.get("_score")
    print(f"loaded {len(scores_by_trial)} TQS scores", flush=True)

    skip = _count_lines(lf_jsonl_path) if resume else 0
    if skip:
        print(f"lf resume: 已完成 {skip}", flush=True)

    lf_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    token_lens: list[int] = []
    n_turns: list[int] = []
    scores_list: list[float] = []
    n_fail = 0
    n_new = 0

    if skip and lf_jsonl_path.is_file():
        with lf_jsonl_path.open() as f:
            for line in f:
                rec = json.loads(line)
                n_turns.append(
                    sum(
                        1
                        for m in (rec.get("messages") or [])
                        if m.get("role") == "assistant"
                    )
                )
                score = rec.get("_score")
                if isinstance(score, dict) and score.get("composite_score") is not None:
                    scores_list.append(score["composite_score"])

    if workers <= 1:
        _init_tokenizer(tokenizer_name, local_files_only)
    mode = "a" if skip else "w"

    def _consume(result: dict[str, Any], out_f) -> None:
        nonlocal n_fail, n_new
        n_new += 1
        if not result.get("ok"):
            n_fail += 1
            print(f"  lf fail {result.get('trial')}: {result.get('error')}", flush=True)
            out_f.write(
                json.dumps(
                    {
                        "messages": [],
                        "_trial_name": result.get("trial"),
                        "_lf_error": result.get("error"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            return
        lf_record = result["lf"]
        out_f.write(json.dumps(lf_record, ensure_ascii=False) + "\n")
        token_lens.append(int(result["n_tok"]))
        n_turns.append(int(result["n_turn"]))
        score = lf_record.get("_score")
        if isinstance(score, dict) and score.get("composite_score") is not None:
            scores_list.append(score["composite_score"])

    with lf_jsonl_path.open(mode) as out_f:
        payloads = _iter_lf_payloads(im_path, scores_by_trial, skip, limit)
        if workers <= 1:
            global _TOKENIZER_NAME, _LOCAL_FILES_ONLY
            _TOKENIZER_NAME = tokenizer_name
            _LOCAL_FILES_ONLY = local_files_only
            for payload in payloads:
                _consume(_lf_worker(payload), out_f)
                if n_new % 20 == 0:
                    out_f.flush()
                    last = token_lens[-1] if token_lens else None
                    print(f"  lf {skip + n_new}  last_tokens={last}", flush=True)
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_tokenizer,
                initargs=(tokenizer_name, local_files_only),
            ) as ex:
                for result in ex.map(_lf_worker, payloads, chunksize=2):
                    _consume(result, out_f)
                    if n_new % 20 == 0:
                        out_f.flush()
                        last = token_lens[-1] if token_lens else None
                        print(f"  lf {skip + n_new}  last_tokens={last}", flush=True)

    n_tok = len(token_lens)
    stats: dict[str, Any] = {
        "tokenizer_name": tokenizer_name,
        "n_new": n_new,
        "n_fail": n_fail,
        "n_lf": _count_lines(lf_jsonl_path),
        "count": n_tok,
    }
    if token_lens:
        total_tokens = int(sum(token_lens))
        stats["token_lens"] = {
            "max": int(max(token_lens)),
            "min": int(min(token_lens)),
            "mean": int(sum(token_lens) / n_tok),
            "gt_128k": int(sum(x > 131072 for x in token_lens)),
        }
        stats["total_tokens"] = total_tokens
        print(
            f"[token_lens]\nMax: {stats['token_lens']['max']}\n"
            f"Min: {stats['token_lens']['min']}\n"
            f"Mean: {stats['token_lens']['mean']}\n"
            f"Total: {total_tokens}"
        )
        print(
            "num of token len larger than 128k: ", stats["token_lens"]["gt_128k"], "\n"
        )
    if n_turns:
        stats["n_turns"] = {
            "max": int(max(n_turns)),
            "min": int(min(n_turns)),
            "mean": int(sum(n_turns) / len(n_turns)),
            "gte_100": int(sum(x >= 100 for x in n_turns)),
        }
        print(
            f"[n_turn]\nMax: {stats['n_turns']['max']}\n"
            f"Min: {stats['n_turns']['min']}\n"
            f"Mean: {stats['n_turns']['mean']}"
        )
        print("num of n_turn >= 100: ", stats["n_turns"]["gte_100"], "\n")
    if scores_list:
        stats["scores"] = {
            "max": round(max(scores_list), 4),
            "min": round(min(scores_list), 4),
            "mean": round(float(sum(scores_list) / len(scores_list)), 4),
        }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps({k: v for k, v in stats.items() if k != "n_new"}, indent=2),
        flush=True,
    )

    print(f"writing compact LF JSON array → {lf_json_path}", flush=True)
    _jsonl_to_json_array(lf_jsonl_path, lf_json_path)
    print(f"LF jsonl: {lf_jsonl_path}", flush=True)
    print(f"LF json:  {lf_json_path}", flush=True)
    print(f"Stats:    {stats_path}", flush=True)


def _jsonl_to_json_array(jsonl_path: Path, json_path: Path) -> None:
    """LLaMA-Factory 官方要 JSON array；流式从 jsonl 包一层，不 indent。"""
    first = True
    with jsonl_path.open() as src, json_path.open("w") as dst:
        dst.write("[\n")
        for line in src:
            line = line.strip()
            if not line:
                continue
            if not first:
                dst.write(",\n")
            dst.write(line)
            first = False
        dst.write("\n]\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--im", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--step", choices=("score", "lf", "all"), default="all")
    ap.add_argument("--tokenizer-name", default=DEFAULT_TOKENIZER_NAME)
    ap.add_argument(
        "--workers", type=int, default=max(1, min(8, (os.cpu_count() or 8) // 4))
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--allow-download", action="store_true")
    args = ap.parse_args()

    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    scores = out / "tqs_scores.jsonl"
    im_v2 = out / "im_v2.jsonl"
    score_summary = out / "tqs_summary.json"
    lf_jsonl = out / "lf.jsonl"
    lf_json = out / "lf.json"
    lf_stats = out / "lf.stats.json"

    if args.step in ("score", "all"):
        print("======== Crafter dataset scoring ========", flush=True)
        run_score(
            args.im,
            scores,
            im_v2,
            score_summary,
            resume=args.resume,
            limit=args.limit,
        )
    if args.step in ("lf", "all"):
        print("======== LF sharegpt save_lf_json ========", flush=True)
        run_lf(
            args.im,
            scores,
            lf_jsonl,
            lf_json,
            lf_stats,
            tokenizer_name=args.tokenizer_name,
            local_files_only=not args.allow_download,
            resume=args.resume,
            limit=args.limit,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
