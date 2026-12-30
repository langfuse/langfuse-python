"""@private"""

import atexit
import os
from datetime import datetime
from queue import Queue
from threading import RLock, Thread
from typing import Callable, Dict, List, Optional, Set, Tuple

from langfuse._client.environment_variables import (
    LANGFUSE_PROMPT_CACHE_DEFAULT_TTL_SECONDS,
)
from langfuse.logger import langfuse_logger as logger
from langfuse.model import PromptClient

DEFAULT_PROMPT_CACHE_TTL_SECONDS = int(
    os.getenv(LANGFUSE_PROMPT_CACHE_DEFAULT_TTL_SECONDS, 60)
)

DEFAULT_PROMPT_CACHE_REFRESH_WORKERS = 1
_SHUTDOWN_SENTINEL = object()


class PromptCacheItem:
    def __init__(self, prompt: PromptClient, ttl_seconds: int):
        self.value = prompt
        self._expiry = ttl_seconds + self.get_epoch_seconds()

    def is_expired(self) -> bool:
        return self.get_epoch_seconds() > self._expiry

    @staticmethod
    def get_epoch_seconds() -> int:
        return int(datetime.now().timestamp())


class PromptCacheRefreshConsumer(Thread):
    _queue: Queue
    _identifier: int
    running: bool = True

    def __init__(self, queue: Queue, identifier: int):
        super().__init__()
        self.daemon = True
        self._queue = queue
        self._identifier = identifier

    def run(self) -> None:
        while self.running:
            task = self._queue.get()

            if task is _SHUTDOWN_SENTINEL:
                self._queue.task_done()
                break

            logger.debug(
                "PromptCacheRefreshConsumer processing task, %s", self._identifier
            )
            try:
                task()
            # Task failed, but we still consider it processed
            except Exception as e:
                logger.warning(
                    "PromptCacheRefreshConsumer encountered an error, cache was not "
                    "refreshed: %s, %s",
                    self._identifier,
                    e,
                )

            self._queue.task_done()

    def pause(self) -> None:
        """Pause the consumer."""
        self.running = False


class PromptCacheTaskManager(object):
    _consumers: List[PromptCacheRefreshConsumer]
    _threads: int
    _queue: Queue
    _processing_keys: Set[str]
    _lock: RLock

    def __init__(self, threads: int = 1):
        self._queue = Queue()
        self._consumers = []
        self._threads = threads
        self._processing_keys = set()
        self._lock = RLock()

        for i in range(self._threads):
            consumer = PromptCacheRefreshConsumer(self._queue, i)
            consumer.start()
            self._consumers.append(consumer)

        atexit.register(self.shutdown)

    def add_task(self, key: str, task: Callable[[], None]) -> None:
        with self._lock:
            if key not in self._processing_keys:
                logger.debug("Adding prompt cache refresh task for key: %s", key)
                self._processing_keys.add(key)
                wrapped_task = self._wrap_task(key, task)
                self._queue.put((wrapped_task))
            else:
                logger.debug(
                    "Prompt cache refresh task already submitted for key: %s", key
                )

    def active_tasks(self) -> int:
        with self._lock:
            return len(self._processing_keys)

    def wait_for_idle(self) -> None:
        self._queue.join()

    def _wrap_task(self, key: str, task: Callable[[], None]) -> Callable[[], None]:
        def wrapped() -> None:
            logger.debug("Refreshing prompt cache for key: %s", key)
            try:
                task()
            finally:
                with self._lock:
                    self._processing_keys.remove(key)
                logger.debug("Refreshed prompt cache for key: %s", key)

        return wrapped

    def shutdown(self) -> None:
        logger.debug(
            "Shutting down prompt refresh task manager, %s consumers,...",
            len(self._consumers),
        )

        atexit.unregister(self.shutdown)

        for consumer in self._consumers:
            consumer.pause()

        for _ in self._consumers:
            self._queue.put(_SHUTDOWN_SENTINEL)

        for consumer in self._consumers:
            try:
                consumer.join()
            except RuntimeError:
                # consumer thread has not started
                pass

        logger.debug("Shutdown of prompt refresh task manager completed.")


class PromptCache:
    _cache: Dict[str, PromptCacheItem]
    _lock: RLock
    _clear_count: int
    _invalidation_counts: Dict[str, int]

    _task_manager: PromptCacheTaskManager
    """Task manager for refreshing cache"""

    def __init__(
        self, max_prompt_refresh_workers: int = DEFAULT_PROMPT_CACHE_REFRESH_WORKERS
    ):
        self._cache = {}
        self._lock = RLock()
        self._clear_count = 0
        self._invalidation_counts = {}
        self._task_manager = PromptCacheTaskManager(threads=max_prompt_refresh_workers)
        logger.debug("Prompt cache initialized.")

    def get(self, key: str) -> Optional[PromptCacheItem]:
        with self._lock:
            return self._cache.get(key, None)

    def get_generation(self, prompt_name: str) -> Tuple[int, int]:
        """Return a token that changes when the prompt is invalidated or the cache is cleared.

        Take it before fetching a prompt and pass it to `set_if_current` or
        `delete_if_current`, so that a response requested before an invalidation
        cannot change the cache after it.
        """
        with self._lock:
            return self._clear_count, self._invalidation_counts.get(prompt_name, 0)

    def set_if_current(
        self,
        key: str,
        value: PromptClient,
        ttl_seconds: Optional[int],
        *,
        prompt_name: str,
        generation: Tuple[int, int],
    ) -> None:
        with self._lock:
            if self.get_generation(prompt_name) != generation:
                logger.debug(
                    "Not caching prompt for key: %s because it was invalidated during the fetch.",
                    key,
                )
                return

            self.set(key, value, ttl_seconds)

    def delete_if_current(
        self, key: str, *, prompt_name: str, generation: Tuple[int, int]
    ) -> None:
        with self._lock:
            if self.get_generation(prompt_name) == generation:
                self.delete(key)

    def set(self, key: str, value: PromptClient, ttl_seconds: Optional[int]) -> None:
        if ttl_seconds is None:
            ttl_seconds = DEFAULT_PROMPT_CACHE_TTL_SECONDS

        with self._lock:
            self._cache[key] = PromptCacheItem(value, ttl_seconds)

    def delete(self, key: str) -> None:
        with self._lock:
            self._cache.pop(key, None)

    def invalidate(self, prompt_name: str) -> None:
        """Invalidate all cached prompts with the given prompt name."""
        with self._lock:
            for key in list(self._cache):
                if key.startswith(prompt_name):
                    del self._cache[key]

            self._invalidation_counts[prompt_name] = (
                self._invalidation_counts.get(prompt_name, 0) + 1
            )

    def add_refresh_prompt_task(self, key: str, fetch_func: Callable[[], None]) -> None:
        logger.debug("Submitting refresh task for key: %s", key)
        self._task_manager.add_task(key, fetch_func)

    def add_refresh_prompt_task_if_current(
        self,
        key: str,
        expected_item: PromptCacheItem,
        fetch_func: Callable[[], None],
    ) -> None:
        with self._lock:
            current_item = self._cache.get(key)
            if (
                current_item is not None
                and current_item is not expected_item
                and not current_item.is_expired()
            ):
                logger.debug(
                    "Skipping refresh task for key: %s because cache is already fresh.",
                    key,
                )
                return

        self.add_refresh_prompt_task(key, fetch_func)

    def clear(self) -> None:
        """Clear the entire prompt cache, removing all cached prompts."""
        with self._lock:
            self._cache.clear()
            self._clear_count += 1
            self._invalidation_counts.clear()

    @staticmethod
    def generate_cache_key(
        name: str, *, version: Optional[int], label: Optional[str]
    ) -> str:
        parts = [name]

        if version is not None:
            parts.append(f"version:{version}")

        elif label is not None:
            parts.append(f"label:{label}")

        else:
            # Default to production labeled prompt
            parts.append("label:production")

        return "-".join(parts)
