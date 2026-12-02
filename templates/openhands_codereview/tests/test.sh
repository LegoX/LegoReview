#!/bin/bash
set -euo pipefail

mkdir -p /logs/verifier

REVIEW_FILE="/workspace/review.json"

# Copy review.json to /logs/ so harbor exports it to host
if [ -f "$REVIEW_FILE" ]; then
    cp "$REVIEW_FILE" /logs/verifier/review.json
fi

# Validate
if [ -f "/logs/verifier/review.json" ] && python3 -c "
import json
d = json.load(open('/logs/verifier/review.json'))
assert 'findings' in d
assert 'overall_correctness' in d
" 2>/dev/null; then
    echo '{"reward": 1.0, "status": "completed"}' > /logs/verifier/reward.json
    echo 1 > /logs/verifier/reward.txt
else
    echo '{"reward": 0.0, "status": "no_output"}' > /logs/verifier/reward.json
    echo 0 > /logs/verifier/reward.txt
fi
