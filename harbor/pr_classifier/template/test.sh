#!/usr/bin/env bash
# Generation 2: strict=False because a `fixed` quote copies a diff line verbatim,
# tabs included, and GLM writes them unescaped; the offline verifier still checks
# the quote byte-for-byte against the diff file.
# Shape only. Whether the labels are *right* is decided later, off-line, against
# the document -- grading it here would show the agent its own score and make the
# reward the thing being optimised rather than the classification.
set -u
VERIFIER_DIR=${CLASSIFIER_VERIFIER_DIR:-/logs/verifier}
ARTIFACTS_DIR=${CLASSIFIER_ARTIFACTS_DIR:-/logs/artifacts}
OUT=${CLASSIFIER_RESULT_PATH:-/workspace/result.json}
PYTHON=${CUSTOM_AGENT_PYTHON:-/opt/classifier/bin/python}
mkdir -p "$VERIFIER_DIR" "$ARTIFACTS_DIR"
fail() { echo "$1" | tee -a "$VERIFIER_DIR/reason.txt"; echo 0 > "$VERIFIER_DIR/reward.txt"; exit 0; }
[ -f "$OUT" ] || fail "result.json is missing from the workspace"
# Preserve the original bytes even when shape validation fails. The offline
# checker reads this artifact after Harbor has removed the task container.
cp "$OUT" "$ARTIFACTS_DIR/result.json" || fail "could not preserve result.json"
[ -x "$PYTHON" ] || fail "classifier Python is unavailable: $PYTHON"
"$PYTHON" -c "
import json,sys
d=json.load(open(sys.argv[1]), strict=False)
assert isinstance(d.get('messages'),dict), 'messages must be an object'
assert isinstance(d.get('defects'),list), 'defects must be a list'
" "$OUT" || fail "result.json is not the expected shape"
echo 1 > "$VERIFIER_DIR/reward.txt"
