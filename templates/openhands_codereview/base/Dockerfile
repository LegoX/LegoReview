# Shared base for every code-review task image.
#
# Only two things differ between instances: which commit of which repository to
# fetch, and the contents of pr.diff.  Everything else is identical across all
# 80k-odd tasks, so it belongs here, built once.
#
# The reason is not tidiness.  On this daemon (Docker 29, containerd overlayfs
# snapshotter, classic builder — no buildx) every instruction costs a snapshot
# commit whether or not it writes anything: `WORKDIR /workspace` measured 13.9s
# and a bare `ARG` 4.3s on an idle daemon.  Layer count, not layer content, is
# what a task build pays for, and that cost multiplies by the trial concurrency
# because Harbor ties build concurrency to `--n-concurrent`.  Moving the fixed
# steps here takes a task from eight instructions to three.
#
#   docker build -t lego-review-base:1 templates/openhands_codereview/base
#
# Bump the tag when this file changes, and rebuild task images: an old base
# silently keeps old packages.
FROM python:3.12-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        git ca-certificates curl bash && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /workspace

WORKDIR /workspace
CMD ["sh", "-c", "sleep infinity"]
