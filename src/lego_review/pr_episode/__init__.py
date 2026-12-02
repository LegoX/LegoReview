"""Shared pull-request data modules used by the PR instance classifier line.

Only four modules live here now:

- ``timeline``: raw GitHub JSON -> recorded-time chain of messages and actions
  (the renderer's and the snapshot binder's source of ``M###``/``E###`` refs);
- ``commit_comment_enrich`` / ``commit_patch_enrich`` / ``github_enrich``:
  resumable GitHub collection used by the enrichment scripts.
"""

__all__ = [
    "commit_comment_enrich",
    "commit_patch_enrich",
    "github_enrich",
    "timeline",
]
