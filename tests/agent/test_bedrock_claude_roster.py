"""Offline policy tests: no AWS account, key or stored session is used."""

from unittest import TestCase
from unittest.mock import patch

from agent.bedrock_claude_roster import (
    CLAUDE_MODELS,
    catalog_visible,
    resolve_bedrock_dispatch,
    resolve_bedrock_model,
)


class TestBedrockClaudeRoster(TestCase):
    def test_fable_denial_cannot_select_another_model_or_reach_auxiliary_sdk(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from agent.auxiliary_client import AnthropicAuxiliaryClient
        from agent.chat_completion_helpers import (
            try_activate_fallback,
            interruptible_api_call,
        )

        agent = SimpleNamespace(
            provider="bedrock",
            model=CLAUDE_MODELS["fable"],
            api_mode="anthropic_messages",
        )
        self.assertFalse(try_activate_fallback(agent))
        with self.assertRaisesRegex(ValueError, "does not match selected Claude"):
            interruptible_api_call(agent, {"model": CLAUDE_MODELS["opus"]})
        sdk = Mock()
        aux = AnthropicAuxiliaryClient(
            sdk,
            agent.model,
            api_key="aws-sdk",
            base_url="https://bedrock-runtime.us-west-2.amazonaws.com",
        )
        with self.assertRaisesRegex(ValueError, "Unsupported Bedrock Claude"):
            aux.chat.completions.create(
                model="global.anthropic.claude-opus-5", messages=[]
            )
        sdk.messages.create.assert_not_called()
        sdk.messages.stream.assert_not_called()

    def test_approved_names_and_unrelated_models(self):
        for family, canonical in CLAUDE_MODELS.items():
            for alias in (
                family,
                "claude-" + family,
                canonical,
                canonical.removeprefix("global.anthropic."),
            ):
                self.assertEqual(resolve_bedrock_model(alias), canonical)
        for other in (
            "global.openai.gpt-6.2-astra-ultrafast",
            "amazon.nova-lite-v1:0",
            "custom-provider.unknown",
        ):
            self.assertTrue(catalog_visible(other))
            self.assertEqual(resolve_bedrock_model(other), other)
        for old in (
            "haiku",
            "sonnet-4.6",
            "anthropic/claude-opus-5",
            "us.anthropic.claude-sonnet-5-5",
            "global.anthropic.claude-fable-5-1",
            "global.anthropic.claude-opus-9",
            "global.anthropic.claude-opus-5-5[1m]",
        ):
            self.assertFalse(catalog_visible(old))
            with self.assertRaisesRegex(ValueError, "Unsupported Bedrock Claude"):
                resolve_bedrock_model(old)

    @patch("agent.bedrock_adapter._get_bedrock_control_client")
    def test_fresh_discovery_and_opaque_profile_dispatch(self, control):
        from agent.bedrock_adapter import discover_bedrock_models, reset_discovery_cache

        reset_discovery_cache()
        self.addCleanup(reset_discovery_cache)
        client = control.return_value
        client.list_foundation_models.return_value = {"modelSummaries": []}
        names = [
            *CLAUDE_MODELS.values(),
            "us.openai.gpt-6-astra",
            "global.anthropic.claude-opus-5",
            "eu.anthropic.claude-sonnet-4-6",
        ]
        profiles = [
            {"inferenceProfileId": mid, "status": "ACTIVE", "models": []}
            for mid in names
        ]
        targets = [
            {
                "modelArn": "arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-haiku-4-5"
            }
        ]
        profiles.append({
            "inferenceProfileId": "lkj098abc123",
            "status": "ACTIVE",
            "models": targets,
        })
        client.list_inference_profiles.return_value = {
            "inferenceProfileSummaries": profiles
        }
        self.assertEqual(
            {x["id"] for x in discover_bedrock_models("us-west-2")}, set(names[:4])
        )
        arn = "arn:aws:bedrock:us-west-2:111111111111:application-inference-profile/lkj098abc123"
        client.get_inference_profile.return_value = {"models": targets}
        with self.assertRaisesRegex(ValueError, "unsupported Bedrock Claude"):
            resolve_bedrock_dispatch(arn)
        client.get_inference_profile.return_value = {
            "models": [
                {
                    "modelArn": "arn:aws:bedrock:us-west-2::foundation-model/amazon.nova-lite-v1:0"
                }
            ]
        }
        self.assertEqual(resolve_bedrock_dispatch(arn), arn)

    def test_static_disk_cache_switch_and_direct_dispatch(self):
        import time
        from hermes_cli import models
        from hermes_cli.model_switch import switch_model
        from run_agent import AIAgent

        old = "global.anthropic.claude-opus-5"
        self.assertEqual(
            [x for x in models._PROVIDER_MODELS["bedrock"] if "claude" in x],
            list(CLAUDE_MODELS.values()),
        )
        cache = {
            "bedrock": {
                "fp": "f",
                "at": time.time(),
                "models": [old, CLAUDE_MODELS["fable"], "us.openai.gpt-6-astra"],
            }
        }
        with (
            patch.object(models, "_load_provider_models_cache", return_value=cache),
            patch.object(models, "_credential_fingerprint", return_value="f"),
        ):
            self.assertEqual(
                models.cached_provider_model_ids("bedrock"),
                [CLAUDE_MODELS["fable"], "us.openai.gpt-6-astra"],
            )
        with patch("agent.bedrock_adapter.discover_bedrock_models") as discover:
            self.assertFalse(
                models.validate_requested_model(old, "aws-bedrock")["accepted"]
            )
            discover.assert_not_called()
        self.assertFalse(
            switch_model(
                old,
                "bedrock",
                CLAUDE_MODELS["opus"],
                user_providers={"bedrock": {"models": [old]}},
            ).success
        )
        with self.assertRaisesRegex(ValueError, "Unsupported Bedrock Claude"):
            AIAgent(model=old, provider="bedrock", api_mode="anthropic_messages")
