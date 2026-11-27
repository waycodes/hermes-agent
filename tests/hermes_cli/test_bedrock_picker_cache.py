"""A cached Bedrock inventory cannot tell the family of an opaque resource ID."""

import time
from unittest.mock import Mock

from agent import bedrock_adapter
from agent.bedrock_claude_roster import profile_visible
from hermes_cli import models


def test_legacy_ids_checked_once_without_extending_ttl(monkeypatch):
    permitted, blocked, unknown = "a" * 12, "b" * 12, "c" * 12
    gpt = "openai.gpt-example"
    created = time.time() - 20
    cache = {"bedrock": {"fp": "scope", "at": created, "models": [permitted, blocked, unknown, gpt]}}
    monkeypatch.setattr(models, "_credential_fingerprint", lambda provider: "scope")
    monkeypatch.setattr(models, "_load_provider_models_cache", lambda: cache.copy())
    monkeypatch.setattr(models, "_save_provider_models_cache", cache.update)
    monkeypatch.setattr(bedrock_adapter, "resolve_bedrock_region", lambda: "us-east-1")
    client = Mock()
    monkeypatch.setattr(bedrock_adapter, "_get_bedrock_control_client", lambda region: client)

    def metadata(inferenceProfileIdentifier):
        backing_models = {permitted: "amazon.nova-example", blocked: "anthropic.claude-example"}
        model = backing_models[inferenceProfileIdentifier]
        return {"models": [{"modelArn": f"arn:aws:bedrock:us-east-1::foundation-model/{model}"}]}

    client.get_inference_profile.side_effect = metadata
    assert models.cached_provider_model_ids("bedrock") == [permitted, gpt]
    assert models.cached_provider_model_ids("bedrock") == [permitted, gpt]
    assert client.get_inference_profile.call_count == 3
    assert cache["bedrock"]["at"] == created

    monkeypatch.setattr(models, "provider_model_ids", lambda provider, **kwargs: [gpt])
    monkeypatch.setenv("AWS_PROFILE", "another-example")
    assert models.cached_provider_model_ids("bedrock") == [gpt]
    assert models.cached_provider_model_ids("bedrock", force_refresh=True) == [gpt]
    assert client.get_inference_profile.call_count == 3


def test_incomplete_live_metadata_cannot_mark_an_opaque_id_as_verified():
    for targets in ([], [{}], [None], [{"modelArn": "unknown-resource"}], [{"modelArn": ":foundation-model/"}]):
        assert not profile_visible("a" * 12, targets)
