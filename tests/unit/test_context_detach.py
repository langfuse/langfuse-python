"""Regression tests for cross-context span detach (langfuse/langfuse#13590).

`start_as_current_observation(end_on_exit=False)` lets `__enter__` and `__exit__`
run in different execution contexts (a manual close on another asyncio task). The
OpenTelemetry span-activation token is then detached in a context it was not
created in, and OTel's own `context.detach` logs `Failed to detach context` on
every such close. The Langfuse span-activation detach must go through
`_detach_context_token_safely`, which swallows that expected mismatch.
"""

import asyncio
import contextvars
import logging

from opentelemetry import trace

from langfuse import Langfuse


def _enter_and_close_across_contexts(client: Langfuse) -> None:
    span = None
    observation = client.start_as_current_observation(
        name="cross-context-span", end_on_exit=False
    )

    def _run() -> None:
        nonlocal span
        # Attach happens here, in an isolated context.
        span = observation.__enter__()

        async def _close_on_other_task() -> None:
            # create_task copies the context, so __exit__ (and its detach) run in a
            # different context than the one __enter__ attached in.
            await asyncio.create_task(_do_exit())

        async def _do_exit() -> None:
            observation.__exit__(None, None, None)

        asyncio.run(_close_on_other_task())

    try:
        contextvars.copy_context().run(_run)
    finally:
        if span is not None:
            span.end()


def test_cross_context_close_does_not_log_detach_error(
    langfuse_memory_client: Langfuse, caplog
) -> None:
    span_before = trace.get_current_span()
    with caplog.at_level(logging.ERROR, logger="opentelemetry.context"):
        _enter_and_close_across_contexts(langfuse_memory_client)

    assert "Failed to detach context" not in caplog.text
    assert trace.get_current_span() is span_before
