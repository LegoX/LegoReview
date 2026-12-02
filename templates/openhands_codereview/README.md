# Teacher task template

`prepare_rollout_hf_tasks.py` reads this template and hashes the instruction, environment, verifier, and task configuration into each generated task receipt.

- `instruction.md` is the review review instruction, with P0–P3 priorities and PR title/body placeholders.
- `environment/Dockerfile` shallow-fetches the merge base and applies `pr.diff` as uncommitted changes. Application errors stop the build.
- `tests/test.sh` collects the report; its reward measures report production, not defect quality.
- Reference findings are host metadata and are excluded from the agent's Docker context.

See [the trajectory guide](../../docs/trajectories.md) for generation, rollout, and admission.
