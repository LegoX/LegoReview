"""The existing OpenHands runtime with a longer API HTTP response timeout."""

from __future__ import annotations

import hashlib
import json

from harbor.agents.custom.openhands_sdk import CustomOpenHandsSDK

from ..config_contract import FRONTIER_HTTP_TIMEOUT_SECONDS

# Actual entrypoint in the frozen v0.1 rollout image, not the newer checkout copy.
RUNTIME_SHA256 = "12e85a335a3e37c2c1f38ccfca223dc384ebe7d66604cc92e867eb45492b0036"


def runtime_with_http_timeout(source: bytes) -> bytes:
    """Change one constructor option; reject runtime drift before any LLM call."""
    if hashlib.sha256(source).hexdigest() != RUNTIME_SHA256:
        raise ValueError("Unexpected frontier OpenHands runtime source")
    anchor = b"    llm = LLM(**llm_kwargs)"
    if source.count(anchor) != 1:
        raise ValueError("OpenHands LLM constructor is not unique")
    option = f'    llm_kwargs["timeout"] = {FRONTIER_HTTP_TIMEOUT_SECONDS}\n'
    return source.replace(anchor, option.encode() + anchor)


class FrontierOpenHandsSDK(CustomOpenHandsSDK):
    """Preserve the mounted runtime and all agent budgets; patch only HTTP wait."""

    _timeout_runtime_ready = False

    def _mounted_runtime_entrypoint(self) -> str:
        if self._timeout_runtime_ready:
            return str(self._LEGACY_RUNTIME_ENTRYPOINT)
        return super()._mounted_runtime_entrypoint()

    async def install(self, environment) -> None:
        self._timeout_runtime_ready = False
        await super().install(environment)
        if self._resolved_python_path == self._legacy_venv_python():
            raise ValueError("Frontier timeout adapter requires the mounted runtime")
        source = self.logs_dir / "runtime_http_timeout_source.py"
        await environment.download_file(
            source_path=super()._mounted_runtime_entrypoint(), target_path=source,
        )
        original = source.read_bytes()
        patched = runtime_with_http_timeout(original)
        target = self.logs_dir / "runtime_http_timeout.py"
        target.write_bytes(patched)
        await environment.exec(
            command="mkdir -p /installed-agent/runtime", user="root",
        )
        await environment.upload_file(
            source_path=target, target_path=str(self._LEGACY_RUNTIME_ENTRYPOINT),
        )
        (self.logs_dir / "runtime_http_timeout.json").write_text(json.dumps({
            "source_sha256": hashlib.sha256(original).hexdigest(),
            "patched_sha256": hashlib.sha256(patched).hexdigest(),
            "http_timeout_seconds": FRONTIER_HTTP_TIMEOUT_SECONDS,
            "agent_budget_changed": False,
        }, indent=2) + "\n")
        self._timeout_runtime_ready = True
