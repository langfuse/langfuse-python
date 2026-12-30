"""Page through `GET /api/public/v2/observations`."""

from typing import Any, AsyncIterator, Iterator, Optional

from langfuse.api import AsyncLangfuseAPI, LangfuseAPI, ObservationsV2Response
from langfuse.api.core import RequestOptions

# The server scans for up to 45 s per request; the client-wide default is 5 s.
_FETCH_TIMEOUT_SECONDS = 60

# An empty scan can time out and ask for the same cursor again. Such pages
# never consume max_items, so a stalled scan needs its own bound.
_MAX_EMPTY_CURSOR_REPEATS = 3


class ObservationCursorGuard:
    """Validate a scan's next checkpoint before exposing or scoring its rows."""

    def __init__(self, cursor: Optional[str]) -> None:
        self._current = cursor
        self._seen = {cursor} if cursor else set()
        self._empty_repeats = 0

    def check(self, next_cursor: Optional[str], *, empty: bool) -> None:
        if not next_cursor:
            return

        if empty and next_cursor == self._current:
            self._empty_repeats += 1
            if self._empty_repeats <= _MAX_EMPTY_CURSOR_REPEATS:
                return

        if next_cursor in self._seen:
            # Never include the opaque cursor in errors or batch logs.
            raise RuntimeError("Observation pagination returned a repeated cursor")

        self._seen.add(next_cursor)
        self._current = next_cursor
        self._empty_repeats = 0


def _with_fetch_timeout(request_options: Optional[RequestOptions]) -> RequestOptions:
    return {"timeout_in_seconds": _FETCH_TIMEOUT_SECONDS, **(request_options or {})}


def _next_limit(limit: int, max_items: Optional[int], fetched: int) -> int:
    return limit if max_items is None else min(limit, max_items - fetched)


def iter_observation_pages(
    api: LangfuseAPI,
    *,
    limit: int,
    cursor: Optional[str],
    max_items: Optional[int],
    request_options: Optional[RequestOptions],
    **params: Any,
) -> Iterator[ObservationsV2Response]:
    options = _with_fetch_timeout(request_options)
    guard = ObservationCursorGuard(cursor)
    fetched = 0
    while max_items is None or fetched < max_items:
        page = api.observations.get_many(
            limit=_next_limit(limit, max_items, fetched),
            cursor=cursor,
            request_options=options,
            **params,
        )
        guard.check(page.meta.cursor, empty=not page.data)
        fetched += len(page.data)
        yield page
        cursor = page.meta.cursor
        if not cursor:
            return


async def aiter_observation_pages(
    api: AsyncLangfuseAPI,
    *,
    limit: int,
    cursor: Optional[str],
    max_items: Optional[int],
    request_options: Optional[RequestOptions],
    **params: Any,
) -> AsyncIterator[ObservationsV2Response]:
    options = _with_fetch_timeout(request_options)
    guard = ObservationCursorGuard(cursor)
    fetched = 0
    while max_items is None or fetched < max_items:
        page = await api.observations.get_many(
            limit=_next_limit(limit, max_items, fetched),
            cursor=cursor,
            request_options=options,
            **params,
        )
        guard.check(page.meta.cursor, empty=not page.data)
        fetched += len(page.data)
        yield page
        cursor = page.meta.cursor
        if not cursor:
            return
