"""Windows-compatible subprocess utilities for tests."""

import asyncio
import os
from typing import Dict, Optional, Any

from chunkhound.utils.windows_constants import get_utf8_env


async def create_subprocess_exec_safe(
    *args: str,
    stdin: Optional[Any] = None,
    stdout: Optional[Any] = None,
    stderr: Optional[Any] = None,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[str] = None,
    **kwargs: Any,
) -> asyncio.subprocess.Process:
    """Create subprocess with Windows-safe encoding settings.

    This function ensures proper UTF-8 encoding for subprocess communication
    on Windows, preventing Unicode encoding errors that break JSON-RPC protocols.
    """
    # Set up environment with UTF-8 encoding for Windows compatibility
    env = get_utf8_env(env)

    return await asyncio.create_subprocess_exec(
        *args, stdin=stdin, stdout=stdout, stderr=stderr, env=env, cwd=cwd, **kwargs
    )


def get_safe_subprocess_env(
    base_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Get environment variables with Windows-safe encoding settings."""
    return get_utf8_env(base_env)


def restore_pinned_global_config(env: Dict[str, str]) -> Dict[str, str]:
    """Put the session global-config pin back after ``CHUNKHOUND_*`` was stripped.

    A subprocess that drops every ``CHUNKHOUND_*`` variable would read the
    developer home config and the central workspace catalog.
    """
    pinned = os.environ.get("CHUNKHOUND_GLOBAL_CONFIG_FILE")
    if pinned:
        env["CHUNKHOUND_GLOBAL_CONFIG_FILE"] = pinned
    return env
