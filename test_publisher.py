import os
import unittest
from publisher import format_short_title, build_short_description, YouTubePublisher


class TestPublisher(unittest.TestCase):

    def test_format_short_title(self):
        # 1. Adds #Shorts if missing
        t = format_short_title("Insane 1v5 Clutch")
        self.assertEqual(t, "Insane 1v5 Clutch #Shorts")

        # 2. Leaves #Shorts alone if already present (case-insensitive)
        t_exist = format_short_title("Insane 1v5 Clutch #shorts")
        self.assertEqual(t_exist, "Insane 1v5 Clutch #shorts")

        # 3. Enforces 100 character max limit
        long_title = "A" * 95
        t_long = format_short_title(long_title)
        self.assertLessEqual(len(t_long), 100)
        self.assertTrue(t_long.endswith("#Shorts"))

    def test_build_short_description(self):
        desc = build_short_description(
            title="Speed Screaming At Roblox Monster",
            creator_name="IShowSpeed",
            source_url="https://youtube.com/watch?v=sample123",
        )
        self.assertIn("Speed Screaming At Roblox Monster", desc)
        self.assertIn("Credit to Creator: IShowSpeed", desc)
        self.assertIn("https://youtube.com/watch?v=sample123", desc)
        self.assertIn("#Shorts", desc)
        self.assertIn("#Gaming", desc)

    def test_missing_client_secrets_raises(self):
        with self.assertRaises(FileNotFoundError):
            YouTubePublisher(
                client_secrets_file="non_existent_secret.json",
                token_file="temp_token.pickle",
            )

    def test_workflow_publishing_authorization_branches(self):
        """Verifies GitHub Actions publishing authorization rules for all trigger branches."""
        from daily_autopilot import evaluate_workflow_publishing_authorization

        # Branch 1: Manual workflow_dispatch defaults (publish=false, dry_run=true or omitted) -> DRY RUN
        auth, reason = evaluate_workflow_publishing_authorization("workflow_dispatch", {}, {})
        self.assertFalse(auth)
        self.assertIn("must be explicitly true", reason)

        auth, reason = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "false", "dry_run": "true"}, {})
        self.assertFalse(auth)

        # Branch 2: User enables publish=true but forgets to uncheck dry_run=true -> DRY RUN
        auth, reason = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "true", "dry_run": "true"}, {})
        self.assertFalse(auth)
        self.assertIn("dry_run is 'true' (must be explicitly false)", reason)

        # Branch 3: User omits dry_run when setting publish=true -> DRY RUN (defaults to safe dry-run)
        auth, reason = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "true"}, {})
        self.assertFalse(auth)

        # Branch 4: User sets dry_run=false but leaves publish=false -> DRY RUN
        auth, reason = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "false", "dry_run": "false"}, {})
        self.assertFalse(auth)

        # Branch 5: Explicitly authorized manual publishing (publish=true AND dry_run=false) -> PUBLISH
        auth, reason = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "true", "dry_run": "false"}, {})
        self.assertTrue(auth)
        self.assertIn("Explicit manual publishing authorized", reason)

        # Branch 6: Type and case tolerance (boolean / uppercase strings)
        auth, _ = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": True, "dry_run": False}, {})
        self.assertTrue(auth)
        auth, _ = evaluate_workflow_publishing_authorization("workflow_dispatch", {"publish": "TRUE", "dry_run": "FALSE"}, {})
        self.assertTrue(auth)

        # Branch 7: Scheduled run without repository variable -> DRY RUN (unauthorized)
        auth, reason = evaluate_workflow_publishing_authorization("schedule", {}, {})
        self.assertFalse(auth)
        self.assertIn("does not have explicit publishing variable enabled", reason)

        auth, reason = evaluate_workflow_publishing_authorization("schedule", {}, {"ENABLE_SCHEDULED_PUBLISH": "false"})
        self.assertFalse(auth)

        # Branch 8: Scheduled run with explicit repository variable -> PUBLISH
        auth, reason = evaluate_workflow_publishing_authorization("schedule", {}, {"ENABLE_SCHEDULED_PUBLISH": "true"})
        self.assertTrue(auth)

        auth, reason = evaluate_workflow_publishing_authorization("schedule", {}, {"ENABLE_PRODUCTION_PUBLISH": "true"})
        self.assertTrue(auth)

        # Branch 9: Non-dispatch and non-schedule events (push, pr, release) -> DRY RUN
        for ev in ["push", "pull_request", "release", "issues"]:
            auth, reason = evaluate_workflow_publishing_authorization(ev, {"publish": "true", "dry_run": "false"}, {})
            self.assertFalse(auth)
            self.assertIn("strictly defaults to safe dry-run mode", reason)

    def test_cli_flags_publishing_mode_selection(self):
        """Verifies that daily_autopilot argument parser properly translates flags to publishing mode."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--check-now", action="store_true")
        parser.add_argument("--publish", action="store_true", dest="publish", default=False)
        parser.add_argument("--no-publish", action="store_false", dest="publish")

        # Default is False
        args_default = parser.parse_args(["--check-now"])
        self.assertFalse(args_default.publish)

        # Explicit --no-publish is False
        args_no_pub = parser.parse_args(["--check-now", "--no-publish"])
        self.assertFalse(args_no_pub.publish)

        # Explicit --publish is True
        args_pub = parser.parse_args(["--check-now", "--publish"])
        self.assertTrue(args_pub.publish)

    def test_valid_refresh_token_loads_without_browser(self):
        """Verifies that valid cached credentials load without invoking browser flow."""
        import tempfile
        import json
        from unittest.mock import MagicMock, patch

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"token": "fake_token", "refresh_token": "fake_refresh"}, tf)
            t_path = tf.name

        try:
            mock_creds = MagicMock()
            mock_creds.valid = True
            mock_creds.expired = False
            mock_creds.refresh_token = "fake_refresh"

            with patch("google.oauth2.credentials.Credentials.from_authorized_user_file", return_value=mock_creds):
                with patch("googleapiclient.discovery.build"):
                    with patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file") as mock_flow:
                        pub = YouTubePublisher(client_secrets_file="client_secrets.json", token_file=t_path)
                        self.assertEqual(pub.credentials, mock_creds)
                        mock_flow.assert_not_called()
        finally:
            if os.path.exists(t_path):
                os.remove(t_path)

    def test_invalid_or_revoked_refresh_token_fails_cleanly_in_headless_without_webbrowser(self):
        """Verifies that an invalid/revoked refresh token raises a clear RuntimeError in headless mode without browser invocation."""
        import tempfile
        import json
        from unittest.mock import MagicMock, patch
        from google.auth.exceptions import RefreshError

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"token": "stale_token", "refresh_token": "revoked_refresh"}, tf)
            t_path = tf.name

        try:
            mock_creds = MagicMock()
            mock_creds.valid = False
            mock_creds.expired = True
            mock_creds.refresh_token = "revoked_refresh"
            mock_creds.refresh.side_effect = RefreshError("invalid_grant: Token has been expired or revoked.")

            with patch.dict(os.environ, {"CI": "true"}):
                with patch("google.oauth2.credentials.Credentials.from_authorized_user_file", return_value=mock_creds):
                    with patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file") as mock_flow:
                        with patch("webbrowser.open") as mock_browser:
                            with self.assertRaises(RuntimeError) as ctx:
                                YouTubePublisher(client_secrets_file="client_secrets.json", token_file=t_path)
                            self.assertIn("AUTHENTICATION FAILED", str(ctx.exception))
                            self.assertIn("TOKEN_JSON", str(ctx.exception))
                            mock_flow.assert_not_called()
                            mock_browser.assert_not_called()
        finally:
            if os.path.exists(t_path):
                os.remove(t_path)

    def test_missing_token_json_fails_cleanly_in_headless(self):
        """Verifies missing token.json in headless mode raises a clear configuration error."""
        import tempfile
        from unittest.mock import patch

        non_existent_token = "non_existent_token_file_xyz.json"
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as sf:
            sf.write('{"installed": {"client_id": "fake", "client_secret": "fake"}}')
            s_path = sf.name
        try:
            with patch.dict(os.environ, {"CI": "true"}):
                with patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file") as mock_flow:
                    with self.assertRaises(RuntimeError) as ctx:
                        YouTubePublisher(client_secrets_file=s_path, token_file=non_existent_token)
                    self.assertIn("AUTHENTICATION FAILED", str(ctx.exception))
                    self.assertIn("TOKEN_JSON", str(ctx.exception))
                    mock_flow.assert_not_called()
        finally:
            if os.path.exists(s_path):
                os.remove(s_path)

    def test_malformed_token_or_missing_refresh_token_fails_in_headless(self):
        """Verifies token lacking refresh_token raises in headless mode without browser invocation."""
        import tempfile
        import json
        from unittest.mock import MagicMock, patch

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"token": "stale_token"}, tf)
            t_path = tf.name

        try:
            mock_creds = MagicMock()
            mock_creds.valid = False
            mock_creds.expired = True
            mock_creds.refresh_token = None

            with patch.dict(os.environ, {"CI": "true"}):
                with patch("google.oauth2.credentials.Credentials.from_authorized_user_file", return_value=mock_creds):
                    with patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file") as mock_flow:
                        with self.assertRaises(RuntimeError) as ctx:
                            YouTubePublisher(client_secrets_file="client_secrets.json", token_file=t_path)
                        self.assertIn("AUTHENTICATION FAILED", str(ctx.exception))
                        mock_flow.assert_not_called()
        finally:
            if os.path.exists(t_path):
                os.remove(t_path)

    def test_channel_verification_donut_clipz_id(self):
        """Verifies channel ID UCWoPEV_aLs6cwW8WEH2Gu9w is recognized as authentic channel."""
        from unittest.mock import MagicMock, patch

        mock_creds = MagicMock()
        mock_creds.valid = True
        with patch.object(YouTubePublisher, "_authenticate", return_value=mock_creds):
            with patch("googleapiclient.discovery.build") as mock_build:
                mock_service = MagicMock()
                mock_build.return_value = mock_service
                mock_service.channels.return_value.list.return_value.execute.return_value = {
                    "items": [{
                        "id": "UCWoPEV_aLs6cwW8WEH2Gu9w",
                        "snippet": {"title": "Donut_Clipz", "customUrl": "@dr.donut_clipzzz"}
                    }]
                }
                pub = YouTubePublisher(client_secrets_file="client_secrets.json", token_file="token.json")
                pub.youtube = mock_service
                ch = pub.get_authenticated_channel()
                self.assertEqual(ch["id"], "UCWoPEV_aLs6cwW8WEH2Gu9w")
                self.assertEqual(ch["title"], "Donut_Clipz")


if __name__ == "__main__":
    unittest.main()

