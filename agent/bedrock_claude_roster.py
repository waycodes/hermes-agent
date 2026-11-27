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
_ACCOUNT_RESOURCE = re.compile(
    r"^arn:[^:]+:bedrock:([^:]+):[0-9]{12}:(application-inference-profile|inference-profile|provisioned-model)/[^/]+$"
)
_OPAQUE_PROFILE_ID = re.compile(r"[a-z0-9]{12}")
_BEDROCK_PROVIDERS = {"bedrock", "aws", "aws-bedrock", "amazon-bedrock", "amazon"}


def pinned_claude(provider, model):
    return (
        isinstance(provider, str)
        and provider.lower() in _BEDROCK_PROVIDERS
        and claude_selector(model)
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


def _opaque_resource(name):
    return isinstance(name, str) and bool(_ACCOUNT_RESOURCE.fullmatch(name) or _OPAQUE_PROFILE_ID.fullmatch(name))


def picker_scope():
    """Identify the region and profile that verified a picker entry."""
    import os
    from agent.bedrock_adapter import resolve_bedrock_region
    from hermes_cli.config import load_config_readonly

    config = load_config_readonly().get("bedrock") or {}
    profile = config.get("profile") if isinstance(config, dict) else None
    region = config.get("region") if isinstance(config, dict) else None
    return {
        "profile": profile or os.getenv("AWS_PROFILE") or os.getenv("AWS_DEFAULT_PROFILE") or "",
        "region": region or resolve_bedrock_region(),
    }


def picker_visible(model_id):
    """An ID-only picker cache cannot establish what an opaque resource serves."""
    if not _opaque_resource(model_id):
        return catalog_visible(model_id)
    try:
        resolve_bedrock_dispatch(model_id)
    except ValueError:
        return False
    return True


def profile_visible(profile_id, targets):
    """Discovery supplies model ARNs even when the application profile ID is opaque."""
    if not catalog_visible(profile_id):
        return False
    opaque = _opaque_resource(profile_id)
    if opaque and not targets:
        return False
    for target in targets:
        arn = target.get("modelArn") if isinstance(target, dict) else None
        if not isinstance(arn, str) or (opaque and ":foundation-model/" not in arn):
            return False
        model_id = arn.rsplit("/", 1)[-1]
        if opaque and not model_id:
            return False
        if claude_selector(model_id) and profile_id != "global." + model_id:
            return False
    return True


def resolve_bedrock_dispatch(name):
    """Identify opaque application profiles through the control plane before the first model call."""
    resource = _ACCOUNT_RESOURCE.fullmatch(name) if isinstance(name, str) else None
    if resource or (isinstance(name, str) and _OPAQUE_PROFILE_ID.fullmatch(name)):
        from agent.bedrock_adapter import _get_bedrock_control_client

        region = resource.group(1) if resource else picker_scope()["region"]
        try:
            client = _get_bedrock_control_client(region)
            if resource and resource.group(2) == "provisioned-model":
                metadata = client.get_provisioned_model_throughput(
                    provisionedModelId=name
                )
                targets = [{"modelArn": metadata.get("foundationModelArn")}]
            else:
                targets = client.get_inference_profile(inferenceProfileIdentifier=name)[
                    "models"
                ]
        except Exception as exc:
            raise ValueError(
                "Cannot verify this Bedrock application profile's underlying model; no inference was sent."
            ) from exc
        if not profile_visible(name, targets):
            raise ValueError(
                "Unverified or unsupported Bedrock Claude application profile. Select an approved global model ID."
            )
    return resolve_bedrock_model(name)


def check_wire_model(provider, api_mode, selected, payload):
    """Middleware or an auxiliary call can change the request ID after selection."""
    if provider not in _BEDROCK_PROVIDERS and api_mode != "bedrock_converse":
        return
    key = "modelId" if api_mode == "bedrock_converse" else "model"
    actual = resolve_bedrock_dispatch(payload.get(key))
    if claude_selector(selected) and actual != resolve_bedrock_model(selected):
        raise ValueError(
            f"Bedrock request does not match selected Claude {selected!r}; no inference was sent."
        )
    if actual is not None:
        payload[key] = actual
