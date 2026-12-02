#!/usr/bin/env python3
"""流式跑 LegoFlow-Trace-Crafter 的 OpenHands SDK → IM 转换。

不 import crafter.utils（会拉 transformers/torch）。校验函数与官方
convert_openhands_sdk_to_im.py 一致；task.path 失效时回退到 task 清单。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party"))
sys.path.insert(0, str(ROOT / "scripts/pipeline"))

from legoflow_trace_crafter.openhands.common import (  # noqa: E402
    extract_text,
    process_tool_call,
)
from oh_max_common import (  # noqa: E402
    bind_export_identity,
    load_metadata_json,
    load_task_index,
)


def _normalize_message(msg: dict[str, Any]) -> dict[str, Any]:
    role = msg.get("role")
    if role in ("system", "user"):
        return {"role": role, "content": extract_text(msg.get("content"))}
    if role == "tool":
        normalized = {"role": "tool", "content": extract_text(msg.get("content"))}
        tool_call_id = msg.get("tool_call_id")
        if isinstance(tool_call_id, str) and tool_call_id:
            normalized["tool_call_id"] = tool_call_id
        return normalized
    if role == "assistant":
        out: dict[str, Any] = {
            "role": "assistant",
            "content": extract_text(msg.get("content")),
            "tool_calls": process_tool_call(msg.get("tool_calls", [])),
        }
        if msg.get("reasoning_content") is not None:
            rc = msg["reasoning_content"]
            out["reasoning_content"] = rc.strip() if isinstance(rc, str) else rc
        return out
    return {"role": role, "content": extract_text(msg.get("content"))}


def build_messages_from_logger_record(
    record: dict[str, Any],
) -> tuple[list[dict[str, Any]] | None, str | None]:
    raw_messages = record["request_body"]["messages"]
    messages = [_normalize_message(m) for m in raw_messages]
    response_body = record.get("response_body") or {}
    choices = response_body.get("choices") or []
    if not choices:
        return None, "no_choices"
    messages.append(_normalize_message(choices[0]["message"]))
    return messages, None


def read_last_successful_jsonl_record(jsonl_path: Path) -> dict[str, Any] | None:
    last = None
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("success") is False:
                continue
            last = record
    return last


def _infer_think_mode(messages: list[dict[str, Any]]) -> str:
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("reasoning_content"):
            return "slow"
    return "fast"


def check_roles(messages: list[dict[str, Any]]) -> bool:
    if not messages:
        return False
    start_idx = 1 if messages[0]["role"] == "system" else 0
    if start_idx >= len(messages):
        return False
    if messages[start_idx]["role"] != "user":
        return False
    if messages[-1]["role"] != "assistant":
        return False
    for idx in range(start_idx + 1, len(messages)):
        role = messages[idx]["role"]
        pre_role = messages[idx - 1]["role"]
        if pre_role == "assistant":
            if role not in ("tool", "user"):
                return False
        elif pre_role == "tool":
            if role not in ("tool", "assistant"):
                return False
        elif pre_role == "user":
            if role != "assistant":
                return False
        else:
            return False
    return True


def check_tool_calls(messages: list[dict[str, Any]]) -> bool:
    assistant_indices = [i for i, m in enumerate(messages)
                         if m.get("role") == "assistant"]
    if not assistant_indices:
        return True
    return all(messages[idx].get("tool_calls") for idx in assistant_indices[:-1])


def check_reasoning_content(
    messages: list[dict[str, Any]],
    think_mode: str,
    *,
    reasoning_content_ratio_threshold: float = 0.2,
) -> bool:
    if think_mode == "fast":
        return True
    assistant_count = 0
    reasoning_count = 0
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        assistant_count += 1
        if msg.get("reasoning_content"):
            reasoning_count += 1
    if assistant_count == 0:
        return True
    return reasoning_count / assistant_count >= reasoning_content_ratio_threshold


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        rec = json.loads(path.read_text(errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None
    return rec if isinstance(rec, dict) else None


def resolve_task_meta(
    trial_dir: Path,
    task_index: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any], str | None]:
    """→ (instance_id, metadata, resolve_note)."""
    config = _load_json(trial_dir / "config.json") or {}
    result = _load_json(trial_dir / "result.json") or {}
    task_cfg = config.get("task") if isinstance(config.get("task"), dict) else {}
    raw_path = task_cfg.get("path")
    task_name = (
        result.get("task_name")
        or task_cfg.get("name")
        or trial_dir.name.rsplit("__", 1)[0]
    )
    note = None
    task_dir = None
    if isinstance(raw_path, str) and raw_path.strip():
        p = Path(raw_path)
        if p.is_dir() and any((p / n).is_file()
                              for n in ("task.toml", "metadata.json")):
            task_dir = p
        else:
            note = "config_task_path_missing"
    info = (task_index.get(str(task_name))
            or task_index.get(trial_dir.name.rsplit("__", 1)[0]))
    if task_dir is None and info and info.get("task_dir"):
        cand = Path(info["task_dir"])
        if cand.is_dir():
            task_dir = cand
            note = note or "task_index_fallback"
    meta = load_metadata_json(task_dir) or {}
    instance_id = (
        meta.get("instance_id")
        or meta.get("task_id")
        or (info or {}).get("instance_id")
        or task_name
    )
    if info:
        if not meta.get("task_type") and info.get("task_type"):
            meta["task_type"] = info["task_type"]
        if info.get("pool"):
            meta.setdefault("pool", info["pool"])
    if task_dir:
        meta.setdefault("_task_dir", str(task_dir))
    meta["instance_id"] = str(instance_id)
    meta = bind_export_identity(meta, info)
    return meta["instance_id"], meta, note


def convert_one(
    trial_dir: Path,
    folder_name: str,
    task_index: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    instance_id, metadata, resolve_note = resolve_task_meta(trial_dir, task_index)
    skip = {
        "merged_name": folder_name,
        "instance_id": instance_id,
        "crafter_ok": False,
        "skip_reason": None,
        "resolve_note": resolve_note,
    }
    traj_file = trial_dir / "agent" / "litellm-trajectory.jsonl"
    try:
        last_record = read_last_successful_jsonl_record(traj_file)
    except FileNotFoundError:
        skip["skip_reason"] = "no_traj_file"
        return None, skip
    except (json.JSONDecodeError, OSError) as e:
        skip["skip_reason"] = f"traj_read_error:{type(e).__name__}"
        return None, skip
    if last_record is None:
        skip["skip_reason"] = "all_success_false"
        return None, skip
    try:
        messages, err = build_messages_from_logger_record(last_record)
    except (KeyError, TypeError, IndexError) as e:
        skip["skip_reason"] = f"parse_error:{type(e).__name__}"
        return None, skip
    if err == "no_choices" or messages is None:
        skip["skip_reason"] = "no_choices"
        return None, skip
    if not check_roles(messages):
        skip["skip_reason"] = "bad_roles"
        return None, skip
    if not check_tool_calls(messages):
        skip["skip_reason"] = "bad_tool_calls"
        return None, skip
    think_mode = _infer_think_mode(messages)
    if not check_reasoning_content(messages, think_mode):
        skip["skip_reason"] = "bad_reasoning"
        return None, skip
    request_body = last_record.get("request_body") or {}
    rec = {
        "messages": messages,
        "tools": request_body.get("tools", []),
        "pseudo_turns": None,
        "think_mode": think_mode,
        "_instance_id": instance_id,
        "_trial_name": folder_name,
        "_gen_params": {
            k: request_body.get(k)
            for k in ("model", "max_tokens", "top_p", "temperature")
            if k in request_body
        },
        "_usage": last_record.get("usage"),
        "_instance_metadata": metadata,
    }
    skip["crafter_ok"] = True
    skip["skip_reason"] = None
    skip["think_mode"] = think_mode
    skip["n_messages"] = len(messages)
    return rec, skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    args = ap.parse_args()

    index_path = args.merged / "index.jsonl"
    if not index_path.is_file():
        raise SystemExit(f"缺少 {index_path}，先跑 oh_max_merge_jobs.py")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    im_path = out_dir / "im.jsonl"
    skip_path = out_dir / "convert_status.jsonl"

    done: set[str] = set()
    if args.resume and skip_path.is_file():
        with skip_path.open() as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["merged_name"])
        print(f"resume: 已完成 {len(done)}", flush=True)

    task_index = load_task_index()
    print(f"task_index {len(task_index)}", flush=True)

    counts = Counter()
    n_new = 0
    with im_path.open("a" if args.resume else "w") as im_f, skip_path.open(
        "a" if args.resume else "w"
    ) as sk_f:
        with index_path.open() as idx_f:
            for line in idx_f:
                row = json.loads(line)
                name = row["merged_name"]
                if name in done:
                    continue
                trial = Path(row["trial_dir"])
                rec, status = convert_one(trial, name, task_index)
                status["source_job"] = row.get("source_job")
                status["batch"] = row.get("batch")
                if rec is not None:
                    rec["_source_job"] = row.get("source_job")
                    rec["_batch"] = row.get("batch")
                    im_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    counts["ok"] += 1
                else:
                    counts[status["skip_reason"] or "unknown"] += 1
                sk_f.write(json.dumps(status, ensure_ascii=False) + "\n")
                n_new += 1
                if n_new % 50 == 0:
                    im_f.flush()
                    sk_f.flush()
                    print(f"  new {n_new}  {dict(counts)}", flush=True)

    summary = {
        "n_status": sum(1 for _ in skip_path.open()),
        "n_im": sum(1 for _ in im_path.open()) if im_path.is_file() else 0,
        "new_this_run": n_new,
        "skip_reasons": dict(counts),
    }
    (out_dir / "convert_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
