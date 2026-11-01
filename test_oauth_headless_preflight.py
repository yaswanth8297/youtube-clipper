"""Comprehensive test suite for Headless YouTube OAuth and Pre-flight Verification.

Verifies:
  1. Valid token refresh in headless mode.
  2. invalid_grant error handling and never invoking browser.
  3. Missing refresh_token rejection.
  4. Missing youtube.upload scope rejection.
  5. Headless environment detection flags.
  6. Mandatory OAuth pre-flight fail-fast in daily_autopilot.py.
  7. Interactive mode blocked in headless environments.
  8. get_authenticated_channel() raises on authentication failures.
  9. No credentials or secrets leaked in logs or error messages.
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from publisher import YouTubePublisher, is_headless


class TestOAuthHeadlessAndPreflight(unittest.TestCase):
    """Test suite ensuring reliable, headless YouTube OAuth authentication."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.client_secrets_path = os.path.join(self.tmpdir.name, "client_secret.json")
        self.token_path = os.path.join(self.tmpdir.name, "token.json")

        self.valid_secrets = {
            "installed": {
                "client_id": "test_client_id_12345.apps.googleusercontent.com",
                "client_secret": "test_secret_67890",
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        }
        with open(self.client_secrets_path, "w", encoding="utf-8") as f:
            json.dump(self.valid_secrets, f)

        self.valid_token = {
            "token": "test_access_token_abcde",
            "refresh_token": "test_refresh_token_fghij",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_id": "test_client_id_12345.apps.googleusercontent.com",
            "scopes": [
                "https://www.googleapis.com/auth/youtube.upload",
                "https://www.googleapis.com/auth/youtube.readonly",
            ],
            "expiry": "2026-10-31T20:00:00Z",
        }
        with open(self.token_path, "w", encoding="utf-8") as f:
            json.dump(self.valid_token, f)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_valid_token_refresh_headless(self):
        """1. When token is expired, creds.refresh succeeds in headless mode without browser."""
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true", "CI": "true"}):
            self.assertTrue(is_headless())

            mock_creds = MagicMock()
            mock_creds.valid = False
            mock_creds.expired = True
            mock_creds.refresh_token = "valid_refresh_token"
            mock_creds.to_json.return_value = json.dumps(self.valid_token)

            def fake_refresh(request):
                mock_creds.valid = True
                mock_creds.expired = False

            mock_creds.refresh.side_effect = fake_refresh

            with patch("google.oauth2.credentials.Credentials.from_authorized_user_file", return_value=mock_creds):
                with patch("publisher.build") as mock_build:
                    pub = YouTubePublisher(
                        client_secrets_file=self.client_secrets_path,
                        token_file=self.token_path,
                    )
                    self.assertIsNotNone(pub.credentials)
                    self.assertTrue(pub.credentials.valid)
                    mock_creds.refresh.assert_called_once()
                    mock_build.assert_called_once_with("youtube", "v3", credentials=mock_creds)

    def test_02_invalid_grant_raises_clear_error_and_never_calls_browser(self):
        """2. When refresh raises invalid_grant, raises RuntimeError and never calls run_local_server."""
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            mock_creds = MagicMock()
            mock_creds.valid = False
            mock_creds.expired = True
            mock_creds.refresh_token = "expired_refresh_token"

            from google.auth.exceptions import RefreshError
            mock_creds.refresh.side_effect = RefreshError("invalid_grant: Token has been expired or revoked.")

            with patch("google.oauth2.credentials.Credentials.from_authorized_user_file", return_value=mock_creds):
                with patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file") as mock_flow:
                    with self.assertRaises(RuntimeError) as ctx:
                        YouTubePublisher(
                            client_secrets_file=self.client_secrets_path,
                            token_file=self.token_path,
                        )
                    err_msg = str(ctx.exception)
                    self.assertIn("AUTHENTICATION FAILED", err_msg)
                    self.assertIn("invalid_grant", err_msg)
                    self.assertIn("TOKEN_JSON", err_msg)
                    mock_flow.assert_not_called()

    def test_03_missing_refresh_token_in_token_json_raises_clear_error(self):
        """3. When token.json lacks refresh_token, raises RuntimeError without opening browser."""
        bad_token = dict(self.valid_token)
        bad_token.pop("refresh_token")
        with open(self.token_path, "w", encoding="utf-8") as f:
            json.dump(bad_token, f)

        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            with patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file") as mock_flow:
                with self.assertRaises(RuntimeError) as ctx:
                    YouTubePublisher(
                        client_secrets_file=self.client_secrets_path,
                        token_file=self.token_path,
                    )
                self.assertIn("contains no 'refresh_token'", str(ctx.exception))
                mock_flow.assert_not_called()

    def test_04_missing_upload_scope_raises_clear_error(self):
        """4. When token lacks youtube.upload scope, raises RuntimeError."""
        bad_token = dict(self.valid_token)
        bad_token["scopes"] = ["https://www.googleapis.com/auth/youtube.readonly"]
        with open(self.token_path, "w", encoding="utf-8") as f:
            json.dump(bad_token, f)

        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            with self.assertRaises(RuntimeError) as ctx:
                YouTubePublisher(
                    client_secrets_file=self.client_secrets_path,
                    token_file=self.token_path,
                )
            self.assertIn("required YouTube upload scope", str(ctx.exception))

    def test_05_headless_detection_environment_flags(self):
        """5. is_headless() correctly detects CI, GITHUB_ACTIONS, and HEADLESS environment flags."""
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            self.assertTrue(is_headless())

        with patch.dict(os.environ, {"CI": "true", "GITHUB_ACTIONS": ""}):
            self.assertTrue(is_headless())

        with patch.dict(os.environ, {"HEADLESS": "1", "GITHUB_ACTIONS": "", "CI": ""}):
            self.assertTrue(is_headless())

    def test_06_mandatory_oauth_preflight_fail_fast_in_daily_autopilot(self):
        """6. When publish=True, invalid OAuth credentials fail fast at Step 0 before video processing."""
        from daily_autopilot import run_daily_autopilot

        mock_fetch = MagicMock()
        mock_pipe = MagicMock()

        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            with patch("daily_autopilot.fetch_eligible_sources", mock_fetch):
                with patch("daily_autopilot.run_pipeline", mock_pipe):
                    with patch("daily_autopilot.assert_publishing_guarded"):
                        # Empty token file to trigger immediate preflight failure
                        empty_token = os.path.join(self.tmpdir.name, "empty_token.json")
                        with open(empty_token, "w", encoding="utf-8") as f:
                            f.write("{}")

                        with patch("os.path.exists", side_effect=lambda p: False if "client" in p else True):
                            with self.assertRaises(RuntimeError) as ctx:
                                run_daily_autopilot(
                                    publish=True,
                                    state_file=os.path.join(self.tmpdir.name, "state.txt"),
                                    uploaded_clips_file=os.path.join(self.tmpdir.name, "clips.json"),
                                )

                            self.assertTrue(
                                "AUTHENTICATION FAILED" in str(ctx.exception)
                                or "YOUTUBE OAUTH CONFIGURATION MISSING" in str(ctx.exception)
                            )
                            # Crucial check: neither sources nor pipeline were invoked
                            mock_fetch.assert_not_called()
                            mock_pipe.assert_not_called()

    def test_07_interactive_mode_forbidden_in_headless_mode(self):
        """7. Requesting interactive authentication in headless mode raises error."""
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            with self.assertRaises(RuntimeError) as ctx:
                YouTubePublisher(
                    client_secrets_file=self.client_secrets_path,
                    token_file=self.token_path,
                    interactive=True,
                )
            self.assertIn("not supported in headless", str(ctx.exception))

    def test_08_get_authenticated_channel_raises_on_auth_failure(self):
        """8. get_authenticated_channel raises RuntimeError when YouTube API returns authentication error."""
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            mock_creds = MagicMock()
            mock_creds.valid = True
            mock_creds.expired = False

            with patch("google.oauth2.credentials.Credentials.from_authorized_user_file", return_value=mock_creds):
                with patch("publisher.build") as mock_build:
                    mock_youtube = MagicMock()
                    mock_build.return_value = mock_youtube
                    mock_youtube.channels().list().execute.side_effect = RuntimeError(
                        "invalid_grant: Token has been expired or revoked"
                    )

                    pub = YouTubePublisher(
                        client_secrets_file=self.client_secrets_path,
                        token_file=self.token_path,
                    )
                    with self.assertRaises(RuntimeError) as ctx:
                        pub.get_authenticated_channel()
                    self.assertIn("AUTHENTICATION FAILED during YouTube API channel verification", str(ctx.exception))

    def test_09_no_credentials_leaked_in_exceptions_or_output(self):
        """9. Exception messages and reports never leak refresh tokens or client secrets."""
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            mock_creds = MagicMock()
            mock_creds.valid = False
            mock_creds.expired = True
            mock_creds.refresh_token = "SECRET_REFRESH_TOKEN_XYZ"

            from google.auth.exceptions import RefreshError
            mock_creds.refresh.side_effect = RefreshError("invalid_grant: Token has been expired or revoked.")

            with patch("google.oauth2.credentials.Credentials.from_authorized_user_file", return_value=mock_creds):
                with self.assertRaises(RuntimeError) as ctx:
                    YouTubePublisher(
                        client_secrets_file=self.client_secrets_path,
                        token_file=self.token_path,
                    )
                msg = str(ctx.exception)
                self.assertNotIn("SECRET_REFRESH_TOKEN_XYZ", msg)
                self.assertNotIn("test_secret_67890", msg)


if __name__ == "__main__":
    unittest.main()
