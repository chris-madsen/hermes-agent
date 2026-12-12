"""Opt-in trusted Harbor transport for the native Codex refresh operation.

The helper is part of the immutable Runner, never a project executable. No
credential is passed on argv, persisted here, or written to diagnostic logs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from hermes_cli.auth_constants import AuthError


def shared_codex_refresh(access_token: str, refresh_token: str, *, timeout_seconds: float) -> dict[str, Any]:
    identity = os.environ.get("ACE_HARBOR_SHARED_OAUTH_ID", "")
    helper = Path("/opt/ace/scripts/harbor_openbao_oauth.py")
    python = Path("/opt/harbor/bin/python")
    if (not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", identity)
            or os.environ.get("HERMES_HOME") != "/run/ace/hermes"
            or not helper.is_file() or helper.is_symlink() or not python.is_file()):
        raise AuthError("Shared Harbor OAuth binding is invalid", provider="openai-codex",
                        code="harbor_refresh_binding", retryable=False)
    try:
        # The helper itself has a bounded lease wait and native refresh timeout.
        # Avoid terminating a live rotation between token POST and durable CAS.
        completed = subprocess.run(
            [str(python), "-I", str(helper), "refresh"],
            input=json.dumps({"id": identity, "access_token": access_token,
                              "refresh_token": refresh_token,
                              "timeout_seconds": timeout_seconds}),
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            timeout=240,
        )
        result = json.loads(completed.stdout)
        if completed.returncode != 0 or not isinstance(result, dict):
            raise ValueError
        if result.get("error"):
            code = result.get("code")
            retry_after = result.get("retry_after")
            raise AuthError("Native shared Codex refresh failed", provider="openai-codex",
                            code=code if isinstance(code, str) else "harbor_refresh_failed",
                            relogin_required=result.get("relogin_required") is True,
                            retry_after=retry_after if type(retry_after) in (int, float) else None,
                            retryable=result.get("retryable") if isinstance(result.get("retryable"), bool) else None)
        if any(not isinstance(result.get(k), str) or not result[k]
               for k in ("access_token", "refresh_token")):
            raise ValueError
        return {k: result[k] for k in ("access_token", "refresh_token", "last_refresh") if k in result}
    except AuthError:
        raise
    except (OSError, ValueError, subprocess.SubprocessError):
        raise AuthError("Shared Harbor OAuth transaction failed", provider="openai-codex",
                        code="harbor_refresh_failed", retryable=False) from None
