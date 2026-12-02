"""Apply the classifier's pinned 1.33.0 reasoning-forwarding policy."""

import importlib.metadata
import re
from pathlib import Path

assert importlib.metadata.version("openhands-sdk") == "1.33.0"
root = Path(
    importlib.metadata.distribution("openhands-sdk").locate_file("openhands/sdk")
)
path = root / "llm/llm.py"
text = path.read_text()
old = (
    'reasoning_effort: Literal["low", "medium", "high", "xhigh", '
    '"none"] | None = Field('
)
new = (
    'reasoning_effort: Literal["low", "medium", "high", "xhigh", '
    '"max", "none"] | None = Field('
)
if old not in text:
    raise RuntimeError("Pinned OpenHands reasoning schema changed")
text = text.replace(old, new, 1)
text, count = re.subn(
    r'(reasoning_effort: Literal\[[^\n]+\] \| None = Field\(\s*)default="high"',
    r'\1default="max"',
    text,
    count=1,
)
assert count == 1
path.write_text(text)
path = root / "llm/utils/model_features.py"
text = path.read_text()
old = "REASONING_EFFORT_MODELS: list[str] = ["
assert old in text
path.write_text(text.replace(old, old + '\n    "glm-5.3-flash",', 1))
path = root / "llm/options/chat_options.py"
text = path.read_text()
old = '            out["reasoning_effort"] = llm.reasoning_effort'
assert old in text
path.write_text(
    text.replace(
        old,
        old + '\n            out["allowed_openai_params"] = sorted('
        'set(out.get("allowed_openai_params") or ()) | {"reasoning_effort"})',
        1,
    )
)
print("Applied reasoning schema, max default, GLM support, and forwarding patches")
