# Per-instance layer only.  Fixed steps (packages, workspace, WORKDIR, CMD) live
# in lego-review-base — see templates/openhands_codereview/base/Dockerfile for
# why layer count is what these builds actually pay for.
FROM lego-review-base:1

COPY pr.diff /tmp/pr.diff

# Reset the index after a three-way apply, then expose added (even ignored)
# files to plain git diff without staging the patch or changing HEAD.
# One instruction, one snapshot commit, for the whole per-instance setup:
#
# Shallow-fetch the merge-base commit only (no full history rewrite). Future
# commits are never downloaded, so the reviewer cannot git-log them. Working
# tree ends at HEAD = merge base with the PR applied but uncommitted.
#
# If the diff does not apply cleanly, FAIL THE BUILD. Never fall back to
# `git apply --reject`: that applies only the hunks it can and drops *.rej files,
# leaving a half-applied (corrupted) tree. The agent would then review code that
# is NOT the real PR, producing both false-positive findings (from the broken
# state) and false negatives (bug code never applied). Better to lose the task
# than to emit a corrupted trajectory.
RUN git init /workspace && \
    git -C /workspace remote add origin "https://github.com/{repo}.git" && \
    git -C /workspace fetch --depth 1 origin {checkout_commit} && \
    git -C /workspace checkout --detach FETCH_HEAD && \
    git -C /workspace remote remove origin && \
    ( git apply --allow-empty /tmp/pr.diff || \
      git apply --3way --allow-empty /tmp/pr.diff || \
      ( echo "ERROR: PR diff did not apply cleanly to base commit; failing build to avoid a corrupted (partially-applied) review workspace." && \
        echo "--- git apply diagnostics (which hunks failed) ---" && \
        git apply --verbose --allow-empty /tmp/pr.diff 2>&1 | tail -30 ; \
        exit 1 ) ) && \
    git reset --mixed HEAD && \
    git ls-files --others -z > /tmp/review-new-files && \
    xargs -0 -r git add --intent-to-add --force -- < /tmp/review-new-files && \
    rm /tmp/review-new-files
