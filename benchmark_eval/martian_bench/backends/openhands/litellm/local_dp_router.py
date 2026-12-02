"""Forward each admitted local trial to its durable vLLM DP replica lease."""

import json
import os
import sqlite3
from pathlib import Path

from litellm.integrations.custom_logger import CustomLogger


def leased_rank(database, trajectory_path):
    path = Path(trajectory_path)
    if path.name != "litellm-trajectory.jsonl" or path.parent.name != "agent":
        raise ValueError("Unexpected trajectory path for DP routing")
    job = path.parents[2].name
    trial = path.parents[1].name
    task, sep, suffix = trial.rpartition("__")
    if not sep or not suffix.isalnum() or len(suffix) < 6:
        raise ValueError("Missing native trial identity for DP routing")
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro",
                         uri=True, timeout=30) as db:
        row = db.execute(
            "SELECT d.rank,e.state FROM dp_leases d "
            "JOIN executions e USING(job,task) WHERE d.job=? AND d.task=?",
            (job, task),
        ).fetchone()
        capacity = db.execute("SELECT capacity FROM control").fetchone()[0]
    if (capacity not in (32, 64) or row is None or row[1] != "running"
            or row[0] not in range(capacity // 8)):
        raise ValueError("No active DP lease for this trial")
    return row[0]


class LocalDPRouter(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        from trajectory_logger import trajectory_logger

        upstreams = json.loads(os.environ.get("LEGO_REVIEW_LOCAL_DP_UPSTREAMS", "[]"))
        if upstreams and (len(upstreams) != 2 or len(set(upstreams)) != 2):
            raise ValueError("Two-node routing requires two distinct upstreams")
        path = trajectory_logger._extract_trajectory_output_path(data)
        if path:
            rank = leased_rank(os.environ["LEGO_REVIEW_LOCAL_DP_DATABASE"], path)
        elif data.get("messages") == [{
            "role": "user",
            "content": "Call execute_bash with command='pwd'. Use the tool now.",
        }]:
            # Existing controller's bounded smoke runs before the pool is created.
            node = data.get("metadata", {}).get("lego_review_preflight_node", 0)
            if node not in range(len(upstreams) or 1):
                raise ValueError("Unknown preflight upstream")
            rank = node * 4
        else:
            raise ValueError("Local DP request lacks a trajectory identity")
        headers = dict(data.get("extra_headers") or {})
        for key in list(headers):
            if key.lower() == "x-data-parallel-rank":
                del headers[key]
        if rank >= 4 and not upstreams:
            raise ValueError("Multi-node DP lease requires upstream bindings")
        if upstreams:
            data["api_base"] = upstreams[rank // 4]
            # Do not reuse a client cached for the YAML's primary endpoint.
            data["client"] = None
            data.setdefault("metadata", {})["local_dp_node"] = rank // 4
            data["metadata"]["local_dp_global_rank"] = rank
        headers["X-data-parallel-rank"] = str(rank % 4)
        data["extra_headers"] = headers
        data.setdefault("metadata", {})["local_dp_rank"] = rank % 4
        return data


local_dp_router = LocalDPRouter()
