from langfuse.langchain.CallbackHandler import _parse_usage_model


def test_standard_tier_input_token_details():
    """Standard tier: audio and cache_read are subtracted from input."""
    usage = {
        "input_tokens": 13,
        "output_tokens": 1,
        "total_tokens": 14,
        "input_token_details": {"audio": 0, "cache_read": 3},
        "output_token_details": {"audio": 0},
    }
    result = _parse_usage_model(usage)
    assert result["input"] == 10  # 13 - 0 (audio) - 3 (cache_read)
    assert result["output"] == 1  # 1 - 0 (audio)
    assert result["total"] == 14


def test_prompt_tokens_details_dict_cached_tokens():
    """OpenAI/LiteLLM: prompt_tokens_details as dict with cached_tokens."""
    usage = {
        "prompt_tokens": 15000,
        "completion_tokens": 500,
        "total_tokens": 15500,
        "prompt_tokens_details": {"cached_tokens": 12000},
    }
    result = _parse_usage_model(usage)
    assert result["input"] == 3000  # 15000 - 12000
    assert result["output"] == 500
    assert result["total"] == 15500
    assert result["input_cached_tokens"] == 12000


def test_prompt_tokens_details_dict_with_cache_creation():
    """OpenAI/LiteLLM: prompt_tokens_details dict + top-level cache_creation."""
    usage = {
        "prompt_tokens": 15000,
        "completion_tokens": 500,
        "total_tokens": 15500,
        "prompt_tokens_details": {"cached_tokens": 12000},
        "cache_creation_input_tokens": 3000,
    }
    result = _parse_usage_model(usage)
    assert result["input"] == 3000  # 15000 - 12000 (cached_tokens only subtracted here)
    assert result["input_cached_tokens"] == 12000
    assert result["cache_creation_input_tokens"] == 3000


def test_prompt_tokens_details_list_vertex_ai():
    """Vertex AI: prompt_tokens_details as list — existing behavior preserved."""
    usage = {
        "prompt_token_count": 1000,
        "candidates_token_count": 200,
        "total_token_count": 1200,
        "prompt_tokens_details": [
            {"modality": "text", "token_count": 800},
            {"modality": "image", "token_count": 200},
        ],
    }
    result = _parse_usage_model(usage)
    assert result["input"] == 0  # 1000 - 800 - 200
    assert result["output"] == 200
    assert result["total"] == 1200
    assert result["input_modality_text"] == 800
    assert result["input_modality_image"] == 200


def test_prompt_tokens_details_dict_empty():
    """Empty dict prompt_tokens_details — no crash, input unchanged."""
    usage = {
        "prompt_tokens": 5000,
        "completion_tokens": 100,
        "total_tokens": 5100,
        "prompt_tokens_details": {},
    }
    result = _parse_usage_model(usage)
    assert result["input"] == 5000
    assert result["output"] == 100


def test_anthropic_cache_creation_nested_dict():
    """Anthropic extended prompt caching: TTL tiers map to canonical keys without inventing an aggregate."""
    usage = {
        "input_tokens": 9454,
        "output_tokens": 380,
        "cache_read_input_tokens": 0,
        "cache_creation": {
            "ephemeral_1h_input_tokens": 0,
            "ephemeral_5m_input_tokens": 2048,
        },
    }
    result = _parse_usage_model(usage)
    assert result == {
        "input": 9454,
        "output": 380,
        "cache_read_input_tokens": 0,
        "input_cache_creation_1h": 0,
        "input_cache_creation_5m": 2048,
    }
    # No nested dict may survive into the final usage model
    assert all(isinstance(v, int) for v in result.values())


def test_anthropic_cache_creation_deduplicates_aggregate():
    """Fully attributed Anthropic cache_creation removes the aggregate to avoid double counting."""
    usage = {
        "input_tokens": 4,
        "output_tokens": 153,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 5544,
        "cache_creation": {
            "ephemeral_5m_input_tokens": 5544,
            "ephemeral_1h_input_tokens": 0,
        },
    }
    result = _parse_usage_model(usage)
    assert result == {
        "input": 4,
        "output": 153,
        "cache_read_input_tokens": 0,
        "input_cache_creation_5m": 5544,
        "input_cache_creation_1h": 0,
    }
    assert sum(result.values()) == 5701


def test_anthropic_cache_creation_keeps_unattributed_remainder():
    """Only unattributed cache creation tokens remain in cache_creation_input_tokens."""
    usage = {
        "input_tokens": 100,
        "output_tokens": 10,
        "cache_creation_input_tokens": 3500,
        "cache_creation": {
            "ephemeral_1h_input_tokens": 1000,
            "ephemeral_5m_input_tokens": 2000,
        },
    }
    result = _parse_usage_model(usage)
    assert result == {
        "input": 100,
        "output": 10,
        "cache_creation_input_tokens": 500,
        "input_cache_creation_1h": 1000,
        "input_cache_creation_5m": 2000,
    }
    assert sum(result.values()) == 3610


def test_anthropic_cache_creation_all_zero():
    """All-zero cache_creation tiers: canonical keys kept, aggregate dropped."""
    usage = {
        "input_tokens": 50,
        "output_tokens": 5,
        "cache_creation_input_tokens": 0,
        "cache_creation": {
            "ephemeral_1h_input_tokens": 0,
            "ephemeral_5m_input_tokens": 0,
        },
    }
    result = _parse_usage_model(usage)
    assert result == {
        "input": 50,
        "output": 5,
        "input_cache_creation_1h": 0,
        "input_cache_creation_5m": 0,
    }


def test_anthropic_cache_creation_ignores_invalid_tiers_and_keeps_aggregate():
    """Empty or non-count cache_creation leaves cache_creation_input_tokens untouched."""
    usage = {
        "input_tokens": 50,
        "output_tokens": 5,
        "cache_creation_input_tokens": 500,
        "cache_creation": {
            "ephemeral_5m_input_tokens": True,
            "ephemeral_1h_input_tokens": -10,
        },
    }
    result = _parse_usage_model(usage)
    assert result == {
        "input": 50,
        "output": 5,
        "cache_creation_input_tokens": 500,
    }


def test_priority_tier_not_subtracted():
    """Priority tier: 'priority' and 'priority_*' keys must NOT be subtracted."""
    usage = {
        "input_tokens": 13,
        "output_tokens": 1,
        "total_tokens": 14,
        "input_token_details": {"audio": 0, "priority_cache_read": 0, "priority": 13},
        "output_token_details": {"audio": 0, "priority_reasoning": 0, "priority": 1},
    }
    result = _parse_usage_model(usage)
    assert result["input"] == 13  # priority keys not subtracted
    assert result["output"] == 1
    assert result["total"] == 14
    # Priority keys are still stored with prefixed names
    assert result["input_priority"] == 13
    assert result["output_priority"] == 1


def test_completion_tokens_details_dict_reasoning_tokens():
    """OpenAI/LiteLLM/DeepSeek: completion_tokens_details dict without prompt_tokens_details."""
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 2500,
        "total_tokens": 3500,
        "completion_tokens_details": {"reasoning_tokens": 2000},
    }
    result = _parse_usage_model(usage)
    assert result["input"] == 1000
    assert result["output"] == 500  # 2500 - 2000
    assert result["total"] == 3500
    assert result["output_reasoning_tokens"] == 2000


def test_completion_tokens_details_dict_with_gateway_extra_fields():
    """OpenRouter/LiteLLM: extra top-level fields (including booleans) preserve reasoning tokens and exclude bools."""
    usage = {
        "prompt_tokens": 1200,
        "completion_tokens": 800,
        "total_tokens": 2000,
        "prompt_tokens_details": {"cached_tokens": 400},
        "completion_tokens_details": {
            "reasoning_tokens": 600,
            "audio_tokens": 0,
            "ignored_none": None,
            "ignored_bool": True,
        },
        "cost": 0.0123,
        "is_byok": False,
    }
    result = _parse_usage_model(usage)
    assert result == {
        "input": 800,  # 1200 - 400
        "output": 200,  # 800 - 600
        "total": 2000,
        "input_cached_tokens": 400,
        "output_reasoning_tokens": 600,
        "output_audio_tokens": 0,
    }
    assert "is_byok" not in result
    assert "output_ignored_none" not in result
    assert "output_ignored_bool" not in result


def test_completion_tokens_details_dict_empty():
    """Empty dict completion_tokens_details — no crash, output unchanged."""
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 250,
        "total_tokens": 1250,
        "completion_tokens_details": {},
    }
    result = _parse_usage_model(usage)
    assert result["input"] == 1000
    assert result["output"] == 250
    assert result["total"] == 1250
