"""Exact native selection and fallbacks for unrelated models."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.bedrock_claude_roster import CLAUDE_MODELS


def test_startup_keeps_claude_pinned_and_gpt_fallback_available(monkeypatch):
    from hermes_cli import runtime_provider
    from hermes_cli.auth import AuthError
    from tui_gateway import server

    denial = AuthError("test provider unavailable")
    alternative = {"provider": "openrouter", "model": "example/gpt"}
    resolve = Mock(side_effect=[denial, denial, alternative])
    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", resolve)
    monkeypatch.setattr(server, "_load_fallback_model", lambda: [alternative])
    with pytest.raises(AuthError) as err:
        server._resolve_runtime_with_fallback({"requested": "bedrock", "target_model": CLAUDE_MODELS["fable"]})
    assert err.value is denial and resolve.call_count == 1
    assert server._resolve_runtime_with_fallback({"requested": "bedrock", "target_model": "openai.gpt-example"}) is alternative


def test_http_route_labels_match_the_model_that_will_run(monkeypatch):
    from gateway.platforms.api_server import APIServerAdapter
    from hermes_cli import config

    adapter = APIServerAdapter.__new__(APIServerAdapter)
    opus, fable = CLAUDE_MODELS["opus"], CLAUDE_MODELS["fable"]
    adapter._model_routes = {"claude-fable": {"provider": "bedrock", "model": fable},
                             "old-alias": {"provider": "bedrock", "model": "anthropic.claude-obsolete"}}
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"model": {"provider": "bedrock", "default": opus}})
    assert adapter._bedrock_model_error("claude-fable") is None
    assert adapter._bedrock_model_error("claude-opus") is None
    assert adapter._bedrock_model_error("old-alias").status == 400
    monkeypatch.setattr(adapter, "_session_model_override_for", lambda key: {"model": opus} if key else None)
    assert adapter._bedrock_model_error("claude-fable", "session").status == 400
    adapter._model_routes[fable] = {"provider": "openrouter", "model": "example/gpt"}
    assert adapter._bedrock_model_error(fable).status == 400


def test_signed_client_preserves_explicit_endpoint_and_profile(monkeypatch):
    from agent import anthropic_adapter
    from hermes_cli import config

    constructor = Mock(return_value=SimpleNamespace())
    monkeypatch.setattr(anthropic_adapter, "_get_anthropic_sdk", lambda: SimpleNamespace(AnthropicBedrock=constructor))
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"bedrock": {"profile": "example-profile"}})
    endpoint = "https://bedrock-runtime-fips.eu-west-1.amazonaws.com"
    anthropic_adapter.build_anthropic_bedrock_client("eu-west-1", base_url=endpoint)
    assert constructor.call_args.kwargs["base_url"] == endpoint
    assert constructor.call_args.kwargs["aws_region"] == "eu-west-1"
    assert constructor.call_args.kwargs["aws_profile"] == "example-profile"
    anthropic_adapter.build_anthropic_bedrock_client("eu-west-1", base_url="https://bedrock-runtime.eu-west-1.amazonaws.com")
    assert "base_url" not in constructor.call_args.kwargs  # Let the SDK honor its own endpoint override.
