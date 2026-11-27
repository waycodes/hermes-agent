"""The supported Claude routes in this Hermes fork's native Bedrock provider."""

import re


CLAUDE_MODELS = {
    "opus": "global.anthropic.claude-opus-5-5",
    "sonnet": "global.anthropic.claude-sonnet-5-5",
    "fable": "global.anthropic.claude-fable-5-2",
}
_CLAUDE_NAME = re.compile(
    r"(?:(?:^|[./:])claude|^(?:opus|sonnet|fable|haiku|mythos))(?:$|[-_.:/\s\[])",
    re.I,
)
_APP_PROFILE = re.compile(
    r"^(?:[a-z0-9]{12}|arn:[^:]+:bedrock:[^:]+:[^:]*:application-inference-profile/[^/]+)$"
)


def claude_selector(name):
    return isinstance(name, str) and bool(_CLAUDE_NAME.search(name.strip()))


def resolve_bedrock_model(name):
    """Canonicalize only supported family aliases. Never upgrade an explicitly requested version."""
    if not claude_selector(name):
        return name
    key = name.strip().lower()
    if key == "claude":
        key = "opus"
    alias = key.removeprefix("claude-")
    if alias in CLAUDE_MODELS:
        return CLAUDE_MODELS[alias]
    for model in CLAUDE_MODELS.values():
        short_name = model.removeprefix("global.anthropic.")
        if (
            key == model
            or key.removeprefix("anthropic/").replace(".", "-") == short_name
        ):
            return model
    raise ValueError(
        f"Unsupported Bedrock Claude model '{name}'. Choose: {', '.join(CLAUDE_MODELS.values())}."
    )


def catalog_visible(model_id):
    return not claude_selector(model_id) or model_id in CLAUDE_MODELS.values()


def profile_visible(profile_id, targets):
    """Discovery supplies model ARNs even when the application profile ID is opaque."""
    if not catalog_visible(profile_id):
        return False
    for target in targets:
        model_id = (target.get("modelArn") or "").rsplit("/", 1)[-1]
        if claude_selector(model_id) and profile_id != "global." + model_id:
            return False
    return True


def resolve_bedrock_dispatch(name):
    """Identify opaque application profiles through the control plane before the first model call."""
    if isinstance(name, str) and _APP_PROFILE.fullmatch(name):
        from agent.bedrock_adapter import (
            _get_bedrock_control_client,
            resolve_bedrock_region,
        )

        region = (
            name.split(":")[3] if name.startswith("arn:") else resolve_bedrock_region()
        )
        try:
            targets = _get_bedrock_control_client(region).get_inference_profile(
                inferenceProfileIdentifier=name
            )["models"]
        except Exception as exc:
            raise ValueError(
                "Cannot verify this Bedrock application profile's underlying model; no inference was sent."
            ) from exc
        if (
            not targets
            or not all(t.get("modelArn") for t in targets)
            or not profile_visible(name, targets)
        ):
            raise ValueError(
                "Unverified or unsupported Bedrock Claude application profile. Select an approved global model ID."
            )
    return resolve_bedrock_model(name)
