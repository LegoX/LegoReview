# Task

You are given one GitHub pull request as a conversation in
`/workspace/input/pr.md`, and the code it changed as diff files under
`/workspace/input/diffs/`. Read them and write one JSON object to
`/workspace/result.json` describing what was raised, how much each thing
matters, where it came from, and what happened to it.

## What the input contains

`pr.md` opens with a `## Contents` index giving the line number of every
section. **Use it.** A file viewer truncates a large file without telling you
which part it kept, so on anything long read by range rather than whole — and
if a read comes back marked as clipped, go back with ranges until you have seen
all of it. A defect you never saw is the one mistake nothing downstream can
catch.

- `### Snapshots` lists every version of the pull request that somebody
  reviewed, as `S1`, `S2`, … in the order they were first reviewed; the final
  head is last. `diffs/S#.diff` is the pull request's **whole change** at that
  version, against its merge base — so two snapshots can be compared file by
  file regardless of rebases. The commits in the episode are the final chain
  only; a commit `E###` may point at `diffs/E###.diff`, that commit's own
  change. Where the history was force-pushed, commits from before the push are
  not listed, and only the snapshot diffs show what changed between two
  versions. `- final chain: j/N` under a commit is its position on the final
  chain; a commit placed after the reviewed snapshot's commit is later than
  the review even when its date is earlier (rebases rewrite dates). A commit
  marked *merge commit* only brings upstream changes in and has no change
  of its own to cite.
- `M###` marks a message you must classify; `E###` marks an event you can
  cite. A review thread sits at the position of its first message with its
  replies nested. Under an inline comment, `- At:` gives the file, the line and
  the snapshot it was written against; `- Code:` says whether that line was
  added by the pull request, removed by it, or unchanged, and shows the end of
  the hunk the reviewer was looking at — its last line is the commented line.
- `- Labels:` lists only labels that hold. `outdated` means the lines the
  comment anchors to were rewritten later — by anything, a fix or a rebase or
  an unrelated edit — so it tells you **where to look**, never what happened.
  `changes_requested` is the state of the review that carried the message.
- A diff marked *not collected* could not be fetched. That says nothing about
  what it contained; it is not evidence.

Read the diffs with `grep -n` on a file name or an identifier, then a short
range around the hit; do not dump whole diff files. **Never run the same
command twice.** A search that returns nothing is an answer — the code is not
there — so change the query or move on; repeating it ends the session without
a result.

Work in three steps, in order. The order is what keeps the judgements from
contaminating each other.

## Step 1 — classify every message, and extract what it raises

Read the chain from the top. For each `M###`, choose one:

- `defect` — raises a concrete problem or requested change
- `other` — everything else: a reply that only explains, accepts, rejects or
  reacts to something already raised; praise, thanks, acknowledgments; status,
  process, bot bookkeeping — including requests about the pull request's
  mechanics: rebase, resolve merge conflicts, update the branch, re-run CI,
  change the title

Every `M###` in the document gets exactly one. A message you consider
irrelevant is `other`, never an omission.

From each `defect` message extract what it asks for. One message can raise
several things; several messages can raise the same thing — both are expressed
by the messages a defect lists in `from`. Merge defects that describe the same
underlying issue, however differently worded; when you cannot tell, keep them
apart.

For each defect record:

- `claim` — one sentence in your own words, preserving the original's modality,
  conditions and scope. Never turn "may fail" into "fails".
- `category` — one short word: `correctness`, `security`, `performance`,
  `maintainability`, `documentation`, `testing`, `design`, or your own.
- `priority` — how much the problem itself matters, judged from the claim and
  the code it points at (the hunk under the comment; open the snapshot diff if
  you need more), **never from what happened to it afterwards**:
  - `P0` — merging it would break something: crash, wrong result, data loss or
    corruption, security hole, build failure, failing tests.
  - `P1` — a substantive problem that should be fixed before merge: a
    functional error in the pull request's own logic, however small (a
    condition, guard or check that is applied when it should not be or not
    applied when it should, an incomplete fix that leaves the case the pull
    request set out to handle unhandled), missing edge-case or error handling,
    performance regression, changed behaviour left untested, an API or design
    mistake, a documentation error that would mislead users.
  - `P2` — an improvement worth making: maintainability, naming, comment or
    documentation accuracy, test readability, duplication, a micro-optimisation,
    an extra test case for behaviour that is already tested.
  - `P3` — a nit, a style or personal preference, or a claim that points at no
    concrete problem at all.
  Priority is a property of the problem, not of how it was said: a question, a
  request for confirmation, a hedge or a blunt demand all get the priority of
  the underlying problem.
- `introduced_in` — where the code the claim is about came from:
  - `pre_existing` — it was in the repository before this pull request. The
    comment sits on an unchanged line and the claim is about that existing
    code, or the claim itself says the problem is pre-existing, unrelated to
    this change, or deferred to a follow-up. An unchanged line is **not**
    pre-existing when the problem is caused by this pull request's change —
    a call site this change broke, a test that stopped testing anything once
    this change altered what it calls, a default this change made wrong: the
    line is old, the problem is new, and the answer is the version that
    introduced the change.
  - `S1` — the pull request's change already contained it at the first
    reviewed snapshot. A comment on an added line of `S1` is this without
    opening anything.
  - `S2`, `S3`, … or `E###` — it was introduced only by that later snapshot
    or commit. For a comment written against `S2` or later: open
    `diffs/S1.diff` and look for the same file and code; if it is there, the
    answer is `S1`; if it is not, name the snapshot (or, where the commit
    diffs show it, the commit) that first contains it.
  - `unknown` — you cannot tell, including when the diff you would need is
    not collected.
  A pull-request-level comment has no anchor; place it by its own words and
  the diffs, or say `unknown`.

## Step 2 — for each defect, choose exactly one behaviour

Take each defect **one at a time** and sweep the whole chain for what happened
to it — separately, so that you look for evidence about *this* defect instead
of attaching whatever you happened to read to whatever you were reading it for.
Choose exactly one:

| behaviour | meaning | verdict |
|---|---|---|
| `accepted` | the PR author, or a maintainer (someone who reviewed, approved or merged this pull request), explicitly accepts it or states that it has been dealt with — including "will do in a follow-up" | supported |
| `changes_requested` | the review that carried the source message requested changes (a printed label) | supported |
| `fixed` | a later commit or snapshot changes the code so that what was asked is addressed — you read the diff | supported |
| `reviewer_conceded` | whoever raised it explicitly retracts or withdraws it | opposed |
| `disputed` | the PR author or a maintainer explicitly rejects it, or a premise of it, and the pull request goes on without it | opposed |
| `unclear` | nothing bears on it either way, the evidence conflicts, or the code you would need is not collected | uncertain |

Rules that settle the hard cases:

1. **`fixed` is read from a diff, never inferred.** Take the defect's file and
   snapshot from its `- At:` line. Open the commits after the source message
   (`diffs/E###.diff` for a later `E###`); where the history was force-pushed,
   compare `diffs/S#.diff` for the source snapshot with the next snapshot's or
   the final head's diff for that file. It is `fixed` when the later change
   addresses what was asked — an applied `suggestion` block is the plainest
   case. Lines being rewritten is not enough: a rename, a rebase or an
   unrelated edit also rewrites lines. An `outdated` label and a commit message
   that mentions the review both only tell you where to look.
2. **Later supersedes earlier.** An author who pushes back and *then* does the
   work has accepted it, or fixed it if the diff shows it.
3. **`accepted`, `reviewer_conceded` and `disputed` are things people said**,
   and need a quote from an `E###` message: `accepted` from the PR author or
   a maintainer (someone who reviewed, approved or merged this pull request),
   `reviewer_conceded` from whoever raised the defect, `disputed` from the PR
   author or a maintainer — and neither `accepted` nor `disputed` ever from the
   person who raised it. A commit, push, merge or resolved thread
   is not someone saying something.
4. **Answering is not accepting.** When the defect is really a question —
   "should this use X?", "did the test run twice?" — a reply that answers it has
   not agreed that anything needs changing. `disputed` needs an explicit
   refusal, or a statement that the code is right as it is; an explanation of
   intent that leaves the request open is `unclear`, however confident. The same goes for
   anything aimed at the pull request rather than at this defect: "thanks",
   "I fixed your comments", "I'm expecting a few regressions".
5. **A defect the PR author raised about their own change** cannot be
   `accepted` on the author's own word — agreeing with oneself is not
   evidence. It is supported through `fixed`, `changes_requested`, or a
   maintainer's `accepted`; otherwise `unclear`.
6. **When more than one applies, take the one backed by code**, then the
   printed label, then words: `fixed` over `changes_requested` over `accepted`.

Cite one `event` and one `quote` for every choice except `unclear`:

- for the three spoken behaviours, `event` is the `E###` printed on the
  heading of the message whose words you quote (never its `M###`), and
  `quote` is those words copied character for character;
- for `changes_requested`, `event` is the review-submitted line or the source
  message carrying the label, and `quote` is `changes_requested`;
- for `fixed`, `event` is the commit `E###` or the snapshot `S#` whose diff
  shows the change — when the change is visible only in a snapshot diff
  (after a force-push), cite the `S#`, never the push event — `path` is a
  file that diff touches, and `quote` is one `+` or `-` line copied exactly
  from **that file's section of that diff file**, not from another commit's
  diff and not a context line.
  A `+` line that already stands in the reviewed snapshot's diff for that
  file is not a fix — after a rebase the same change reappears in a later
  commit; quote what actually changed after the review, or choose `unclear`.

Add `why`, one short sentence. Every cited event must be later than every
message the defect came from; a snapshot counts as later when it was first
reviewed after them.

## Step 3 — read it back

Write `/workspace/result.json`, then open both it and the document again and
check what you wrote against it: every `M###` classified, every `from` ref real,
every quote present verbatim where you said it was, every cited event later
than the messages the defect came from, every `introduced_in` either
`pre_existing`, `unknown`, or a snapshot or commit id printed in the document.
Where you chose `unclear`, look once more at the diffs after the source message
for a change to the file it names — that is the one people most often miss.

Fix what does not hold, then stop.

## Output

**Write your answer to `/workspace/result.json`.** That file is the deliverable;
nothing you say in the conversation is read. The input directory is read-only —
write nothing else, anywhere.

One JSON object, nothing else in the file.

```json
{
  "pr": "owner/repo#123",
  "messages": {"M001": "defect", "M002": "other", "M003": "other"},
  "defects": [
    {"from": ["M001", "M009"],
     "claim": "Handle empty input before reading item 0.",
     "category": "correctness",
     "priority": "P1", "introduced_in": "S1",
     "behavior": "fixed", "event": "E011", "path": "src/parse.py",
     "quote": "+    if not items:",
     "why": "E011 adds the empty-input guard the reviewer asked for."},
    {"from": ["M004"],
     "claim": "The helper could be renamed to say what it returns.",
     "category": "maintainability",
     "priority": "P2", "introduced_in": "pre_existing",
     "behavior": "accepted", "event": "E006",
     "quote": "Good point, I'll do that in a follow-up.",
     "why": "The author agreed and deferred it."}
  ]
}
```

`path` appears only with `fixed`. `event` and `quote` are omitted only for
`unclear`. A pull request that raises nothing has an empty `defects` list — a
valid and common answer.
