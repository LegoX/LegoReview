#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
RF=/workspace/review.json
if [ ! -f "$RF" ]; then
    echo '{}' > /logs/verifier/review.json
    echo '{"reward": 0.0, "status": "no_review"}' > /logs/verifier/reward.json
    echo 0 > /logs/verifier/reward.txt
    exit 0
fi

# Preserve model output even when it is malformed. The host-side collector can
# repair common JSON escaping errors, while verifier reward remains a strict
# execution-contract signal.
cp "$RF" /logs/verifier/review.json
cp "$RF" /logs/verifier/review.raw.json
if python3 - "$RF" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    review = json.load(handle)
assert isinstance(review.get("findings"), list)
assert review.get("overall_correctness") in {
    "patch is correct", "patch is incorrect"
}
assert isinstance(review.get("overall_explanation"), str) and review[
    "overall_explanation"
].strip()
confidence = review.get("overall_confidence_score")
assert isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
assert 0 <= confidence <= 1
for finding in review["findings"]:
    assert isinstance(finding, dict)
    assert isinstance(finding.get("title"), str) and finding["title"].strip()
    assert isinstance(finding.get("body"), str) and finding["body"].strip()
    assert finding.get("priority") in {"P0", "P1", "P2", "P3"}
    confidence = finding.get("confidence_score")
    assert isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
    assert 0 <= confidence <= 1
    location = finding.get("code_location")
    assert isinstance(location, dict)
    path = location.get("absolute_file_path")
    assert isinstance(path, str) and path.strip()
    line_range = location.get("line_range")
    assert isinstance(line_range, dict)
    start, end = line_range.get("start"), line_range.get("end")
    assert isinstance(start, int) and not isinstance(start, bool) and start > 0
    assert isinstance(end, int) and not isinstance(end, bool) and end >= start
PY
then
    echo '{"reward": 1.0, "status": "completed"}' > /logs/verifier/reward.json
    echo 1 > /logs/verifier/reward.txt
else
    echo '{"reward": 0.0, "status": "invalid_review"}' > /logs/verifier/reward.json
    echo 0 > /logs/verifier/reward.txt
fi
