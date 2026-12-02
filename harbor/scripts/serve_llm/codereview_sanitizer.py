"""Request sanitizer for API compatibility.

Strips or fixes fields that cause errors on upstream providers:
  - web_search_options: not supported by GLM
  - tools with empty parameters: GLM requires {type: "object", properties: {}}
  - top_p: rejected by some upstream APIs on Responses API calls

Register in litellm_config.yaml alongside trajectory_logger:
  callbacks: "trajectory_logger.trajectory_logger,codereview_sanitizer.codereview_sanitizer"
"""

import os

from litellm.integrations.custom_logger import CustomLogger

# Models known to need tool sanitization
_SANITIZE_MODELS = {"glm-5.1", "glm-5.2", "glm-5.1-FP8", "glm-5.2-FP8"}

# Top-level fields to strip (not recognized by non-OpenAI providers)
_STRIP_FIELDS = {"web_search_options"}

# Retain top_p for local sampling; omit it only for providers that reject it.
_STRIP_TOP_P_MODELS = {
    "claude-opus-4-6",
    "claude-opus-4-8",
    *_SANITIZE_MODELS,
}

# OpenHands LITELLM_EXTRA_BODY fields that LiteLLM treats as top-level OpenAI
# params. They are not in openai/deepseek supported_openai_params, so they
# must live in extra_body: drop_params=true would drop them, drop_params=false
# raises UnsupportedParamsError (seen with reasoning_effort).
_PROMOTE_TO_EXTRA_BODY = ("thinking", "reasoning_effort", "chat_template_kwargs")


class CodeReviewSanitizer(CustomLogger):

    def _needs_sanitize(self, payload: dict) -> bool:
        model = payload.get("model", "")
        return any(m in model for m in _SANITIZE_MODELS)

    def _sanitize_tools(self, tools: list) -> list:
        """Fix tool definitions that non-OpenAI models reject."""
        sanitized = []
        for tool in tools:
            if tool.get("type") != "function":
                continue
            func = tool.get("function", {})
            params = func.get("parameters")
            # Empty parameters {} → proper schema
            if isinstance(params, dict) and "type" not in params:
                func["parameters"] = {
                    "type": "object",
                    "properties": params.get("properties", {}),
                }
            sanitized.append(tool)
        return sanitized

    def _promote_to_extra_body(self, data: dict) -> dict:
        """Move unknown OpenAI params from top-level into ``extra_body``.

        The OpenHands SDK sends ``LITELLM_EXTRA_BODY`` fields as top-level
        JSON keys.  LiteLLM then validates them against the OpenAI provider
        param list.  Keep them in ``extra_body`` so the openai SDK merges
        them into the upstream HTTP body (api.z.ai / llm1).
        """
        extra_body = data.get("extra_body")
        if not isinstance(extra_body, dict):
            extra_body = {}

        optional_params = data.get("optional_params")
        for key in _PROMOTE_TO_EXTRA_BODY:
            value = data.pop(key, None)
            if value is not None and key not in extra_body:
                extra_body[key] = value
            if isinstance(optional_params, dict):
                opt_value = optional_params.pop(key, None)
                if opt_value is not None and key not in extra_body:
                    extra_body[key] = opt_value

        if extra_body:
            data["extra_body"] = extra_body
        return data

    @staticmethod
    def _alias_reasoning_for_vllm(data: dict) -> dict:
        """Copy assistant `reasoning_content` to `reasoning` on history messages.

        Preserve both keys for SDK replay and vLLM chat-template rendering.
        An existing reasoning value takes precedence.
        """
        messages = data.get("messages")
        if not isinstance(messages, list):
            return data
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            reasoning = message.get("reasoning_content")
            if not isinstance(reasoning, str) or not reasoning:
                continue
            if not message.get("reasoning"):
                message["reasoning"] = reasoning
        return data

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if not isinstance(data, dict):
            return data

        data = self._promote_to_extra_body(data)
        data = self._alias_reasoning_for_vllm(data)

        model = str(data.get("model", ""))
        if any(token in model for token in _STRIP_TOP_P_MODELS):
            data.pop("top_p", None)
            optional_params = data.get("optional_params")
            if isinstance(optional_params, dict):
                optional_params.pop("top_p", None)

        if not self._needs_sanitize(data):
            return data

        # Strip unsupported top-level fields
        for field in _STRIP_FIELDS:
            data.pop(field, None)

        # Also strip from optional_params
        optional_params = data.get("optional_params")
        if isinstance(optional_params, dict):
            for field in _STRIP_FIELDS:
                optional_params.pop(field, None)

        # Fix tool schemas
        if "tools" in data and isinstance(data["tools"], list):
            data["tools"] = self._sanitize_tools(data["tools"])

        return data


codereview_sanitizer = CodeReviewSanitizer()
