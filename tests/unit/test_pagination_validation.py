import asyncio
from types import SimpleNamespace

import pytest

from langfuse._client.pagination import aiter_observation_pages, iter_observation_pages


def test_iter_observation_pages_rejects_invalid_limit_or_max_items():
    api = SimpleNamespace(observations=None)
    with pytest.raises(ValueError, match="limit"):
        list(iter_observation_pages(api, limit=0, cursor=None, max_items=None, request_options=None))
    with pytest.raises(ValueError, match="max_items"):
        list(iter_observation_pages(api, limit=10, cursor=None, max_items=-1, request_options=None))


def test_aiter_observation_pages_rejects_invalid_limit_or_max_items():
    api = SimpleNamespace(observations=None)

    async def collect(limit: int, max_items: int | None):
        return [
            p
            async for p in aiter_observation_pages(
                api, limit=limit, cursor=None, max_items=max_items, request_options=None
            )
        ]

    with pytest.raises(ValueError, match="limit"):
        asyncio.run(collect(0, None))
    with pytest.raises(ValueError, match="max_items"):
        asyncio.run(collect(10, -1))
