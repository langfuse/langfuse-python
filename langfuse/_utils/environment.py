"""@private"""

import math
import os
from typing import Optional

from langfuse.logger import langfuse_logger

common_release_envs = [
    # Render
    "RENDER_GIT_COMMIT",
    # GitLab CI
    "CI_COMMIT_SHA",
    # CircleCI
    "CIRCLE_SHA1",
    # Heroku
    "SOURCE_VERSION",
    # Travis CI
    "TRAVIS_COMMIT",
    # Jenkins (commonly used variable, but can be customized in Jenkins setups)
    "GIT_COMMIT",
    # GitHub Actions
    "GITHUB_SHA",
    # Bitbucket Pipelines
    "BITBUCKET_COMMIT",
    # Azure Pipelines
    "BUILD_SOURCEVERSION",
    # Drone CI
    "DRONE_COMMIT_SHA",
]


def get_common_release_envs() -> Optional[str]:
    for env in common_release_envs:
        if env in os.environ:
            return os.environ[env]
    return None


def get_positive_int_env(name: str) -> Optional[int]:
    """Return a positive integer from env var ``name``, or None to use the default.

    Unset and blank values return None silently. Other invalid values log a
    warning and return None.
    """
    raw_value = os.environ.get(name, "").strip()
    if not raw_value:
        return None

    try:
        value = int(raw_value)
    except ValueError:
        value = 0

    if value > 0:
        return value

    langfuse_logger.warning(
        "Invalid %s=%r. Expected a positive integer. Using the default value.",
        name,
        raw_value,
    )
    return None


def get_positive_float_env(name: str) -> Optional[float]:
    """Return a positive finite float from env var ``name``, or None to use the default.

    Unset and blank values return None silently. Other invalid values log a
    warning and return None.
    """
    raw_value = os.environ.get(name, "").strip()
    if not raw_value:
        return None

    try:
        value = float(raw_value)
    except ValueError:
        value = math.nan

    if math.isfinite(value) and value > 0:
        return value

    langfuse_logger.warning(
        "Invalid %s=%r. Expected a positive number. Using the default value.",
        name,
        raw_value,
    )
    return None
