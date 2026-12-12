"""The opt-in transport never changes ordinary native OAuth behavior."""
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


from hermes_cli import auth_codex
from hermes_cli.auth_constants import AuthError
from hermes_cli.harbor_oauth_refresh import shared_codex_refresh


class HarborOAuthRefreshTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)

    def test_native_refresh_dispatches_only_for_explicit_harbor_binding(self):
        os.environ.__setitem__("ACE_HARBOR_SHARED_OAUTH_ID", "fixture")
        with patch("hermes_cli.harbor_oauth_refresh.shared_codex_refresh",
                   return_value={"access_token": "fixture-next", "refresh_token": "fixture-rotation"}) as shared:
            result = auth_codex.refresh_codex_oauth_pure("fixture-a", "fixture-r", timeout_seconds=17)
        assert result["refresh_token"] == "fixture-rotation"
        shared.assert_called_once_with("fixture-a", "fixture-r", timeout_seconds=17)


    def test_native_refresh_ordinary_profile_uses_original_http_path(self):
        os.environ.pop("ACE_HARBOR_SHARED_OAUTH_ID", None)
        response = SimpleNamespace(status_code=200, json=lambda: {
            "access_token": "fixture-next", "refresh_token": "fixture-rotation"})
        with patch.object(auth_codex, "_codex_http_client") as http:
            http.return_value.__enter__.return_value.post.return_value = response
            result = auth_codex.refresh_codex_oauth_pure("fixture-a", "fixture-r")
        assert result["refresh_token"] == "fixture-rotation"
        http.return_value.__enter__.return_value.post.assert_called_once()


    def test_shared_refresh_uses_private_stdin_and_propagates_native_error(self):
        os.environ.__setitem__("ACE_HARBOR_SHARED_OAUTH_ID", "fixture")
        os.environ.__setitem__("HERMES_HOME", "/run/ace/hermes")
        with patch.object(Path, "is_file", return_value=True), patch.object(Path, "is_symlink", return_value=False), patch(
            "hermes_cli.harbor_oauth_refresh.subprocess.run",
            return_value=SimpleNamespace(returncode=0, stdout=json.dumps({
                "error": True, "code": "codex_rate_limited", "retry_after": 15, "retryable": True}))) as run:
            with self.assertRaises(AuthError) as error:
                shared_codex_refresh("fixture-secret-a", "fixture-secret-r", timeout_seconds=20)
        assert error.exception.code == "codex_rate_limited"
        assert error.exception.retry_after == 15
        assert error.exception.retryable is True
        args, kwargs = run.call_args
        assert args[0] == ["/opt/harbor/bin/python", "-I", "/opt/ace/scripts/harbor_openbao_oauth.py", "refresh"]
        assert "fixture-secret-r" not in repr(args)
        assert json.loads(kwargs["input"])["refresh_token"] == "fixture-secret-r"


    def test_invalid_binding_cannot_fall_back_to_direct_refresh(self):
        os.environ.__setitem__("ACE_HARBOR_SHARED_OAUTH_ID", "fixture")
        os.environ.__setitem__("HERMES_HOME", "/tmp/untrusted")
        with patch.object(auth_codex, "_codex_http_client") as http:
            with self.assertRaises(AuthError) as error:
                auth_codex.refresh_codex_oauth_pure("fixture-a", "fixture-r")
        assert error.exception.code == "harbor_refresh_binding"
        http.assert_not_called()


if __name__ == "__main__":
    unittest.main()
