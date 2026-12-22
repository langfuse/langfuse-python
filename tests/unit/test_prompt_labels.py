from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from langfuse._client.client import Langfuse
from langfuse.api import Prompt_Chat, Prompt_Text


def _client_with_mock_api():
    prompts_api = Mock()
    prompts_api.create.side_effect = lambda request: (
        Prompt_Chat(
            type="chat",
            name="p",
            version=1,
            config={},
            tags=[],
            labels=[],
            prompt=[],
        )
        if request.type == "chat"
        else Prompt_Text(
            type="text", name="p", version=1, config={}, tags=[], labels=[], prompt=""
        )
    )
    prompt_version_api = Mock()
    client = object.__new__(Langfuse)
    client._resources = SimpleNamespace(
        api=SimpleNamespace(prompts=prompts_api, prompt_version=prompt_version_api),
        prompt_cache=Mock(),
    )

    return client, prompts_api, prompt_version_api


@pytest.mark.parametrize(
    ("prompt_type", "prompt"),
    [("text", "Hello {{name}}"), ("chat", [{"role": "user", "content": "Hi"}])],
)
def test_create_prompt_default_labels_are_not_shared_between_calls(prompt_type, prompt):
    client, prompts_api, _ = _client_with_mock_api()

    client.create_prompt(name="p", prompt=prompt, type=prompt_type)
    first_labels = prompts_api.create.call_args.kwargs["request"].labels
    assert first_labels == []

    first_labels.append("production")
    client.create_prompt(name="p", prompt=prompt, type=prompt_type)

    assert prompts_api.create.call_args.kwargs["request"].labels == []


def test_create_prompt_passes_explicit_labels_through():
    client, prompts_api, _ = _client_with_mock_api()

    client.create_prompt(name="p", prompt="Hello", labels=["production"])

    assert prompts_api.create.call_args.kwargs["request"].labels == ["production"]


def test_update_prompt_default_new_labels_are_not_shared_between_calls():
    client, _, prompt_version_api = _client_with_mock_api()

    client.update_prompt(name="p", version=1)
    first_labels = prompt_version_api.update.call_args.kwargs["new_labels"]
    assert first_labels == []

    first_labels.append("production")
    client.update_prompt(name="p", version=1)

    assert prompt_version_api.update.call_args.kwargs["new_labels"] == []
