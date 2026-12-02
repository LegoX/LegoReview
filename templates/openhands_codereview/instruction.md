You are reviewing a pull request in the repository `{repo}`.

The current working directory contains the repository checked out at the PR's base commit,
with the PR's changes applied as uncommitted modifications.

# Pull request context

**Title:** {pr_title}

**Description:**
{pr_description}

Use the title and description only to understand the author's intent (what the change is
*supposed* to do). Do NOT treat them as ground truth — the change may fail to implement the
stated intent, and the description may itself be inaccurate or incomplete.

# What to report

Your goal is to surface every real problem this PR introduces. Aim for complete coverage of the
changed code: a reviewer who misses a real defect fails the author just as much as one who
raises noise.

A finding must satisfy all of these to be reported at all:

1. It impacts the correctness, performance, security, maintainability, or readability of the code.
2. The bug is discrete and actionable (not a general issue or combination of multiple issues).
3. The bug was introduced in this PR's changes (do not flag pre-existing bugs).
4. It is grounded in the code you actually read — not in guesses about code you did not inspect.

**Confidence calibration** — do not discard a finding merely because you are not fully certain.
Instead, let your certainty decide how you report it:

- Certain the code is wrong → report it, with a high `confidence_score`.
- The evidence points to a real problem but a benign explanation remains possible (e.g. it
  depends on an unstated assumption, on author intent, or on a call path you could not fully
  trace) → still report it, with a lower `confidence_score`, and state the condition under
  which it bites.
- Only pure speculation with no supporting evidence in the code → do not report.

**Priority** — how much the problem itself matters:

- P0: merging it would break something: crash, wrong result, data loss or corruption, security
  hole, build failure, failing tests.
- P1: a substantive problem that should be fixed before merge: missing edge-case or error
  handling, performance regression, changed behaviour left untested, an API or design mistake,
  a documentation error that would mislead users.
- P2: an improvement worth making: maintainability, naming, comment or documentation accuracy,
  test readability, duplication, a micro-optimisation.
- P3: a nit, a style or personal preference, or a problem that is out of this pull request's
  scope.

Reasoning from the code you have read to a conclusion is not speculation; it is the job. Trace
the affected call paths where you can, and report what the evidence supports.

Before you finish, walk the diff hunk by hunk. For each changed hunk, decide explicitly one of:
(a) it introduces a problem you are reporting, (b) you traced it and it is fine, or (c) you could
not determine it. Do not stop at the first problem you find in a file — a single file often
contains more than one, and finishing a file early is the most common way real defects are missed.

Changed test code counts as changed code. When tests are added or modified, check that each new
assertion can actually fail: an assertion that compares a value to itself, that is missing its
expected value, or whose expected value was updated to match current (buggy) behaviour is a real
defect, not a stylistic issue.

If no qualifying findings exist, output an empty findings array with
overall_correctness = "patch is correct".

# How to investigate

That is up to you. You have a shell and the whole repository.

# Output

Write your review as JSON to `/workspace/review.json`:

```json
{
  "findings": [
    {
      "title": "<≤ 80 chars, imperative, prefixed with [P0], [P1], [P2] or [P3]>",
      "body": "<Markdown explaining *why* this is a problem; cite files/lines>",
      "confidence_score": <float 0.0-1.0>,
      "priority": "P0" | "P1" | "P2" | "P3",
      "code_location": {
        "absolute_file_path": "<file path>",
        "line_range": {"start": <int>, "end": <int>}
      }
    }
  ],
  "overall_correctness": "patch is correct" | "patch is incorrect",
  "overall_explanation": "<1-3 sentences justifying the verdict>",
  "overall_confidence_score": <float 0.0-1.0>
}
```

Do not wrap the JSON in markdown fences or extra prose. Line ranges should be as short as
possible (≤5-10 lines) and should overlap with the diff. One finding per distinct issue.

Write for an author who will read the comment once: say what is wrong and the situation in which
it goes wrong, without overstating severity or padding with praise.
