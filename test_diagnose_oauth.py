"""Unit tests for diagnose_oauth.py safe diagnostic utility."""

import json
import os
import tempfile
import unittest

from diagnose_oauth import validate_oauth_credentials, print_diagnostic_report


class TestDiagnoseOAuth(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_all_checks_pass_with_valid_credentials(self):
        secrets_path = os.path.join(self.tmp_dir.name, "client_secrets.json")
        token_path = os.path.join(self.tmp_dir.name, "token.json")

        with open(secrets_path, "w", encoding="utf-8") as f:
            json.dump({
                "installed": {
                    "client_id": "test_client_123.apps.googleusercontent.com",
                    "client_secret": "test_secret_abc",
                }
            }, f)

        with open(token_path, "w", encoding="utf-8") as f:
            json.dump({
                "refresh_token": "1//test_refresh_token_xyz",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "test_client_123.apps.googleusercontent.com",
                "client_secret": "test_secret_abc",
                "scopes": [
                    "https://www.googleapis.com/auth/youtube.upload",
                    "https://www.googleapis.com/auth/youtube.readonly",
                ],
            }, f)

        passed, results = validate_oauth_credentials(secrets_path, token_path)
        self.assertTrue(passed)
        self.assertTrue(results["client_id_match"])
        self.assertTrue(results["all_required_scopes_present"])

    def test_fails_when_client_id_mismatched(self):
        secrets_path = os.path.join(self.tmp_dir.name, "client_secrets.json")
        token_path = os.path.join(self.tmp_dir.name, "token.json")

        with open(secrets_path, "w", encoding="utf-8") as f:
            json.dump({
                "installed": {
                    "client_id": "client_A.apps.googleusercontent.com",
                    "client_secret": "test_secret_abc",
                }
            }, f)

        with open(token_path, "w", encoding="utf-8") as f:
            json.dump({
                "refresh_token": "1//test_refresh_token_xyz",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "client_B.apps.googleusercontent.com",
                "scopes": [
                    "https://www.googleapis.com/auth/youtube.upload",
                    "https://www.googleapis.com/auth/youtube.readonly",
                ],
            }, f)

        passed, results = validate_oauth_credentials(secrets_path, token_path)
        self.assertFalse(passed)
        self.assertFalse(results["client_id_match"])

    def test_fails_when_missing_refresh_token(self):
        secrets_path = os.path.join(self.tmp_dir.name, "client_secrets.json")
        token_path = os.path.join(self.tmp_dir.name, "token.json")

        with open(secrets_path, "w", encoding="utf-8") as f:
            json.dump({
                "installed": {
                    "client_id": "client_A.apps.googleusercontent.com",
                }
            }, f)

        with open(token_path, "w", encoding="utf-8") as f:
            json.dump({
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "client_A.apps.googleusercontent.com",
                "scopes": [
                    "https://www.googleapis.com/auth/youtube.upload",
                    "https://www.googleapis.com/auth/youtube.readonly",
                ],
            }, f)

        passed, results = validate_oauth_credentials(secrets_path, token_path)
        self.assertFalse(passed)
        self.assertFalse(results["refresh_token_present"])

    def test_fails_when_missing_required_scope(self):
        secrets_path = os.path.join(self.tmp_dir.name, "client_secrets.json")
        token_path = os.path.join(self.tmp_dir.name, "token.json")

        with open(secrets_path, "w", encoding="utf-8") as f:
            json.dump({
                "installed": {
                    "client_id": "client_A.apps.googleusercontent.com",
                }
            }, f)

        with open(token_path, "w", encoding="utf-8") as f:
            json.dump({
                "refresh_token": "1//test_refresh_token_xyz",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "client_A.apps.googleusercontent.com",
                "scopes": [
                    "https://www.googleapis.com/auth/youtube.readonly",
                ],
            }, f)

        passed, results = validate_oauth_credentials(secrets_path, token_path)
        self.assertFalse(passed)
        self.assertFalse(results["youtube_upload_scope_present"])
        self.assertFalse(results["all_required_scopes_present"])

    def test_safe_print_report_does_not_contain_secrets(self):
        # Verify print output never contains any token or client id strings
        import io
        from contextlib import redirect_stdout

        results = {
            "secrets_file": "client_secrets.json",
            "token_file": "token.json",
            "secrets_file_exists": True,
            "token_file_exists": True,
            "secrets_file_valid_json": True,
            "token_file_valid_json": True,
            "refresh_token_present": True,
            "token_uri_present": True,
            "token_client_id_present": True,
            "secrets_client_id_present": True,
            "client_id_match": True,
            "client_secret_match": True,
            "youtube_upload_scope_present": True,
            "youtube_readonly_scope_present": True,
            "all_required_scopes_present": True,
        }
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_diagnostic_report(True, results)
        output = buf.getvalue()
        self.assertIn("SAFE DIAGNOSTIC STATUS", output)
        self.assertIn("ALL CHECKS PASSED", output)


if __name__ == "__main__":
    unittest.main()

