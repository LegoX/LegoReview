"""Every rule is asserted twice: that the chrome went and the finding stayed.

The second assertion is the point of the module, so a test that only checks a
message got shorter is not enough here.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pipeline.extract_bot_conclusions import (  # noqa: E402
    extract,
    is_bot,
    normalize_login,
)

# --------------------------------------------------------------------------
# coderabbitai
# --------------------------------------------------------------------------

CODERABBIT_REVIEW = """**Actionable comments posted: 1**

<details>
<summary>\U0001f9f9 Nitpick comments (1)</summary><blockquote>

<details>
<summary>src/fu-console.c (1)</summary><blockquote>

`123-124`: **Use `\\033` instead of `\\e` for ANSI escape sequences.**

`\\e` is a non-standard GNU extension not recognized by MSVC.

</blockquote></details>

</blockquote></details>

<details>
<summary>ℹ️ Review info</summary>

<details>
<summary>\U0001f4e5 Commits</summary>

Reviewing files that changed between 6370a9e and 924e563.

</details>

<details>
<summary>\U0001f4d2 Files selected for processing (2)</summary>

* `src/fu-console-test.c`
* `src/fu-console.c`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->"""


def test_coderabbit_keeps_the_finding_and_drops_the_inventory():
    out = extract("coderabbitai[bot]", CODERABBIT_REVIEW)
    assert "Actionable comments posted: 1" in out
    assert "Nitpick comments (1)" in out
    assert "src/fu-console.c (1)" in out
    assert "non-standard GNU extension" in out
    assert "`123-124`" in out
    assert "Files selected for processing" not in out
    assert "924e563" not in out
    assert "auto-generated comment by CodeRabbit" not in out


CODERABBIT_NESTED = """**Actionable comments posted: 1**

<details>
<summary>Review details</summary>

<details>
<summary>Commits</summary>

Files that changed between 3484db1 and f096378.

</details>

<details>
<summary>Additional comments not posted (2)</summary><blockquote>

<details>
<summary>connector.go (1)</summary><blockquote>

`183-200`: **Ensure proper error handling for charset settings.**

</blockquote></details>

</blockquote></details>

</details>"""


def test_coderabbit_never_drops_a_chrome_block_that_wraps_findings():
    # "Review details" is chrome, but in this (older) layout it contains the
    # findings block; dropping on the outer summary deletes real comments.
    out = extract("coderabbitai", CODERABBIT_NESTED)
    assert "Additional comments not posted (2)" in out
    assert "Ensure proper error handling for charset settings." in out
    assert "connector.go (1)" in out
    assert "3484db1" not in out


CODERABBIT_PROMPT = """_⚠️ Potential issue_ | _\U0001f7e0 Major_

**Major: leaked buffers from `sql_escape()`.**

`sql_escape()` allocates memory but the pointer is never freed.

Also applies to: 1043-1064

<details>
<summary>\U0001f916 Prompt for AI Agents</summary>

```
Verify each finding against the current code and only fix it if needed.

In `@nanomq/pub_handler.c` around lines 856 - 877, assign the escaped value to
a temporary char* and free it after appending.
```

</details>"""


def test_coderabbit_drops_the_prompt_addressed_at_another_ai():
    out = extract("coderabbitai", CODERABBIT_PROMPT)
    assert "Major: leaked buffers" in out
    assert "\U0001f7e0 Major" in out
    assert "Also applies to: 1043-1064" in out
    assert "Verify each finding against the current code" not in out
    assert "Prompt for AI Agents" not in out


# --------------------------------------------------------------------------
# cursor
# --------------------------------------------------------------------------

CURSOR_BUG = """### Bug: cursor_reset writes ANSI codes despite --strip-ansi

<!-- **Medium Severity** -->

<!-- DESCRIPTION START -->
In `mirror_write_frame` the frame is stripped of ANSI codes, but then
`cursor_reset(STDOUT_FILENO)` is called unconditionally.
<!-- DESCRIPTION END -->

<!-- LOCATIONS START
src/client/mirror.c#L183-L186
src/client/mirror.c#L20-L21
LOCATIONS END -->
<a href="https://cursor.com/open?data=eyJhbGciOiJSUzI1NiJ9.PADPADPAD" \
target="_blank"><picture><source media="(prefers-color-scheme: dark)" \
srcset="https://cursor.com/fix-in-cursor-dark.svg"><img alt="Fix in Cursor" \
src="https://cursor.com/fix-in-cursor.svg"></picture></a>"""


def test_cursor_promotes_severity_and_locations_out_of_html_comments():
    out = extract("cursor", CURSOR_BUG)
    assert "**Medium Severity**" in out
    assert "src/client/mirror.c#L183-L186" in out
    assert "src/client/mirror.c#L20-L21" in out
    assert "cursor_reset(STDOUT_FILENO)" in out
    assert "eyJhbGciOiJSUzI1NiJ9" not in out
    assert "fix-in-cursor" not in out


def test_cursor_survives_the_renderer_stripping_html_comments_afterwards():
    # The promotion is worthless if it is undone downstream, so assert the
    # promoted text contains no comment markers of its own.
    out = extract("cursor", CURSOR_BUG)
    assert "<!--" not in out and "-->" not in out


# --------------------------------------------------------------------------
# greptile-apps
# --------------------------------------------------------------------------

GREPTILE_DUPLICATE = """**Inconsistent log destination in new test**

The new test reverts to `/dev/stderr`, which may not be writable in CI.

<details><summary>Prompt To Fix With AI</summary>

`````markdown
This is a comment left during a code review.
Path: tests/test_ds_notify.py
Line: 288

Comment:
**Inconsistent log destination in new test**

The new test reverts to `/dev/stderr`, which may not be writable in CI.

How can I resolve this? If you propose a fix, please make it concise.
`````
</details>

<sub>Last reviewed commit: 1508928</sub>"""

GREPTILE_UNIQUE = """<h3>Greptile Summary</h3>

This PR adds NMDA support to the northbound framework.

<details><summary>Prompt To Fix All With AI</summary>

`````markdown
This is a comment left during a code review.
Path: lib/northbound_oper.c
Line: 1493

Comment:
**Redundant walk condition - second clause is always true**

The added condition is logically redundant because the flag is only set when
both callbacks are null.

How can I resolve this? If you propose a fix, please make it concise.
`````

</details>"""


def test_greptile_drops_the_prompt_when_it_only_restates_the_comment():
    out = extract("greptile-apps", GREPTILE_DUPLICATE)
    assert "Inconsistent log destination in new test" in out
    assert "How can I resolve this?" not in out
    assert "Last reviewed commit" not in out
    assert out.count("may not be writable in CI") == 1


def test_greptile_keeps_a_finding_that_exists_only_inside_the_prompt():
    out = extract("greptile-apps", GREPTILE_UNIQUE)
    assert "Redundant walk condition" in out
    assert "logically redundant" in out
    assert "How can I resolve this?" not in out


def test_greptile_badge_severity_becomes_text():
    body = (
        '<a href="#"><img alt="P2" '
        'src="https://greptile-static-assets.s3.amazonaws.com/badges/p2.svg">'
        "</a> **Default case scale limit**\n\nThe scale is truncated."
    )
    out = extract("greptile-apps", body)
    assert "P2" in out
    assert "Default case scale limit" in out


# --------------------------------------------------------------------------
# sourcery-ai
# --------------------------------------------------------------------------

SOURCERY = """**issue (code-quality):** Avoid conditionals in tests.
([`no-conditionals-in-tests`](https://docs.sourcery.ai/no-conditionals-in-tests))

<details><summary>Explanation</summary>Avoid complex code, like conditionals,
in test functions.

Google's software engineering guidelines says: "Clear tests are trivially
correct upon inspection".
</details>

<details>
<summary>Here's what I looked at during the review</summary>

- \U0001f7e2 **Security**: all looks good
- \U0001f7e1 **Testing**: 1 issue found
</details>

<details>
<summary>Tips and commands</summary>

- **Trigger a new review:** Comment `@sourcery-ai review`.
</details>"""


def test_sourcery_keeps_the_finding_and_the_scorecard():
    out = extract("sourcery-ai", SOURCERY)
    assert "Avoid conditionals in tests." in out
    assert "no-conditionals-in-tests" in out
    assert "**Testing**: 1 issue found" in out
    assert "trivially" not in out
    assert "Trigger a new review" not in out


# --------------------------------------------------------------------------
# codecov
# --------------------------------------------------------------------------

CODECOV = """## [Codecov](https://app.codecov.io/gh/o/r/pull/154?dropdown=coverage&\
src=pr&el=h1&utm_medium=referral&utm_source=github&utm_content=comment&\
utm_campaign=pr+comments&utm_term=Zachary) Report
:x: Patch coverage is `5.88235%` with `32 lines` missing coverage.
:white_check_mark: All tests successful. No failed tests found.

<details><summary>Additional details and impacted files</summary>

```diff
@@            Coverage Diff             @@
##           master     #154      +/-   ##
==========================================
- Coverage   61.19%   60.93%   -0.26%
==========================================
```

| [Flag](https://app.codecov.io/gh/o/r/pull/154/flags?src=pr&el=flags&\
utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr) \
| Coverage Δ | |
|---|---|---|

> Powered by [Codecov](https://app.codecov.io/gh/o/r/pull/154?dropdown=\
coverage&src=pr&el=footer&utm_medium=referral&utm_source=github&utm_content=\
comment&utm_campaign=pr+comments&utm_term=Zachary).
</details>"""


def test_codecov_keeps_the_verdict_and_the_delta_and_drops_the_tables():
    out = extract("codecov", CODECOV)
    assert "Patch coverage is `5.88235%`" in out
    assert "All tests successful" in out
    assert "- Coverage   61.19%   60.93%   -0.26%" in out
    assert "utm_campaign" not in out
    assert "Powered by" not in out
    assert "Coverage Δ" not in out


CODECOV_TESTS = """### :x: 5 Tests Failed:
| Tests completed | Failed | Passed | Skipped |
|---|---|---|---|
| 881 | 5 | 876 | 13 |
<details><summary>View the top 3 failed test(s) by shortest run time</summary>

> <pre><code>::init_read_cleanup_cycle</code></pre>

</details>

<sub>\U0001f4cb Got 3 mins? [Take this short survey](https://forms.gle/x) \
to help us improve.</sub>"""


def test_codecov_keeps_failing_test_names():
    out = extract("codecov", CODECOV_TESTS)
    assert "5 Tests Failed" in out
    assert "::init_read_cleanup_cycle" in out
    assert "short survey" not in out


# --------------------------------------------------------------------------
# github-actions
# --------------------------------------------------------------------------

BARECHECK = (
    "<h3>Barecheck - Code coverage report</h3>Total: <b>24.57%</b>\n\n"
    "Your code coverage diff: <b>0.01% ▴</b>\n\n"
    "<details><summary>Uncovered files and lines</summary><table><tbody>"
    "<tr><td>web-app/src/App.tsx</td><td>1-7, 12, 21-22</td></tr>"
    "</tbody></table></details>"
)


def test_github_actions_barecheck_keeps_the_two_line_verdict():
    out = extract("github-actions", BARECHECK)
    assert "Barecheck - Code coverage report" in out
    assert "24.57%" in out
    assert "0.01%" in out
    assert "web-app/src/App.tsx" not in out


def test_github_actions_leaves_an_unrecognised_workflow_alone():
    body = (
        "## Integration Test Results (macos)\n\n"
        "69 tests 60 ✅  9 \U0001f4a4 0 ❌\n\nResults for commit 8f4392b2."
    )
    out = extract("github-actions", body)
    assert "69 tests 60 ✅" in out
    assert "Results for commit 8f4392b2." in out


# --------------------------------------------------------------------------
# copilot
# --------------------------------------------------------------------------

COPILOT = """## Pull request overview

Syncs changes from `Release/v0.7.7` into `main`.

<details>
<summary>Show a summary per file</summary>

| File | Description |
| ---- | ----------- |
| web-app/src/services/threads/default.ts | Alters thread transformation. |
</details>

<details>
<summary>Comments suppressed due to low confidence (1)</summary>

**web-app/src/containers/ChatInput.tsx:1567**
* The highlighting logic relies on `!currentThread?.assistants?.length`.
</details>

---

\U0001f4a1 <a href="/o/r/new/main/.github">Add Copilot custom instructions</a> \
for smarter reviews."""


def test_copilot_keeps_suppressed_comments_and_drops_the_file_table():
    out = extract("copilot-pull-request-reviewer", COPILOT)
    assert "Comments suppressed due to low confidence (1)" in out
    assert "web-app/src/containers/ChatInput.tsx:1567" in out
    assert "Alters thread transformation" not in out
    assert "Add Copilot custom instructions" not in out


# --------------------------------------------------------------------------
# gemini-code-assist
# --------------------------------------------------------------------------

GEMINI = """![high](https://www.gstatic.com/codereviewagent/high-priority.svg)

Reducing the maximum value of `supportVnodes` from 4096 to 1024 is a breaking
change.

<details>
<summary><b>Using Gemini Code Assist</b></summary>

You can request assistance by commenting `/gemini review`.
</details>

[^1]: Review the [Privacy Notices](https://policies.google.com/privacy)."""


def test_gemini_priority_image_becomes_a_word():
    out = extract("gemini-code-assist", GEMINI)
    assert "**high priority**" in out
    assert "breaking\nchange" in out
    assert "/gemini review" not in out
    assert "Privacy Notices" not in out


# --------------------------------------------------------------------------
# chatgpt-codex-connector
# --------------------------------------------------------------------------

CODEX = """**<sub><sub>![P1 Badge](https://img.shields.io/badge/P1-orange?\
style=flat)</sub></sub>  Retry validation when user/me returns 404**

The new credential flow only falls back when `/user/me` returns `502`.

Useful? React with \U0001f44d / \U0001f44e.

<details> <summary>ℹ️ About Codex in GitHub</summary>

Reviews are triggered when you open a pull request for review.
</details>"""


def test_codex_keeps_the_badge_and_the_finding():
    out = extract("chatgpt-codex-connector", CODEX)
    assert "P1 Badge" in out
    assert "Retry validation when user/me returns 404" in out
    assert "returns `502`" in out
    assert "React with" not in out
    assert "Reviews are triggered" not in out


# --------------------------------------------------------------------------
# sonarqubecloud
# --------------------------------------------------------------------------

SONAR = """## [![Quality Gate Failed](https://sonarsource.github.io/qg-failed.png \
'Quality Gate Failed')](https://sonarcloud.io/dashboard?id=r&pullRequest=7307) \
**Quality Gate failed**
Failed conditions
![](https://sonarsource.github.io/failed-16px.png '') \
[C Reliability Rating on New Code](https://sonarcloud.io/dashboard?id=r) \
(required ≥ A)

![](https://sonarsource.github.io/light_bulb-16px.png '') Catch issues before \
they fail your Quality Gate with our IDE extension"""


def test_sonarqube_keeps_the_gate_and_the_failed_condition():
    out = extract("sonarqubecloud", SONAR)
    assert "Quality Gate Failed" in out
    assert "**Quality Gate failed**" in out
    assert "C Reliability Rating on New Code" in out
    assert "required ≥ A" in out
    assert "IDE extension" not in out


# --------------------------------------------------------------------------
# fallback
# --------------------------------------------------------------------------


def test_fallback_keeps_the_whole_message():
    body = (
        "\U0001f6df *Devin Lifeguard* found 1 likely issues in this PR\n"
        "- `declare-const-pointers` [snippet](https://github.com/o/r/blob/"
        "1718348f9373c23296d5c7802be178877bf73bb9/wolfcrypt/src/dilithium.c"
        "#L8492): Change the signatures to use `const void* heap`."
    )
    out = extract("devin-ai-integration", body)
    assert "found 1 likely issues" in out
    assert "declare-const-pointers" in out
    assert "Change the signatures to use `const void* heap`." in out
    # A permalink under the length threshold is left whole, target included.
    assert "1718348f9373c23296d5c7802be178877bf73bb9/wolfcrypt" in out


def test_fallback_keeps_a_short_link_target():
    body = "Build failed:\n  * [travis-ci/push](https://travis-ci.org/b/719128472)"
    out = extract("bors", body)
    assert "https://travis-ci.org/b/719128472" in out


def test_fallback_drops_a_signed_link_target_but_keeps_its_text():
    body = "[Fix in Web](https://cursor.com/agents?data=" + "e" * 400 + ")"
    out = extract("some-unknown-bot", body)
    assert out == "Fix in Web"


def test_fallback_decodes_a_shields_badge_that_carries_the_count():
    body = (
        "# Jit Security Scan Results\n\n"
        "![CRITICAL](https://img.shields.io/badge/CRITICAL-0-red) "
        "![HIGH](https://img.shields.io/badge/HIGH-2-orange)\n\n"
        "**2 security findings were detected in this PR**"
    )
    out = extract("jit-ci", body)
    assert "CRITICAL: 0" in out
    assert "HIGH: 2" in out
    assert "2 security findings were detected" in out


def test_markup_rules_do_not_reach_inside_a_code_block():
    body = (
        "The highlighting logic is wrong.\n\n"
        "```tsx\n"
        '<div className="flex items-center gap-2 w-full">\n'
        "  <!-- keep me -->\n"
        "  <img alt=\"x\" src=\"y\">\n"
        "</div>\n"
        "```\n"
    )
    out = extract("copilot-pull-request-reviewer", body)
    assert '<div className="flex items-center gap-2 w-full">' in out
    assert "<!-- keep me -->" in out
    assert '<img alt="x" src="y">' in out


def test_an_empty_body_stays_empty():
    assert extract("coderabbitai", "") == ""
    assert extract("coderabbitai", "   \n\n ") == ""


def test_extraction_is_a_pure_function_of_its_inputs():
    for login, body in (
        ("coderabbitai", CODERABBIT_REVIEW),
        ("cursor", CURSOR_BUG),
        ("greptile-apps", GREPTILE_UNIQUE),
        ("codecov", CODECOV),
        ("nobody-in-particular", COPILOT),
    ):
        first = extract(login, body)
        assert first == extract(login, body)
        # Re-running on its own output must not eat more: the rules are for
        # bot markup, and the second pass sees text that has none left.
        assert extract(login, first) == first


def test_login_normalisation_and_bot_detection():
    assert normalize_login("CodeRabbitAI[bot]") == "coderabbitai"
    assert extract("coderabbitai[bot]", CODERABBIT_PROMPT) == extract(
        "coderabbitai", CODERABBIT_PROMPT
    )
    # Ten of Cursor's messages arrive with actor_type "unknown" and a login
    # with no [bot] suffix; a type-only check reads them as human.
    assert is_bot("cursor", "unknown")
    assert is_bot("coderabbitai[bot]", "Bot")
    assert is_bot("wolfssl-fenrir-bot", "unknown")
    assert not is_bot("giuseppe", "User")
    assert not is_bot("", "")
