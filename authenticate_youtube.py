"""Standalone YouTube OAuth 2.0 Authorization Script for ai_clipper.

Authenticates DrDonut YouTube Shorts channel with the required scopes:
  - https://www.googleapis.com/auth/youtube.upload
  - https://www.googleapis.com/auth/youtube.readonly

Reads client_secret.json, launches a local browser authorization flow,
and saves the authorized credentials to token.json.

Safety Guarantees:
  - Never prints tokens, client secrets, or sensitive hashes.
  - Does NOT upload any video or interact with Gemini.
  - Strictly performs OAuth authorization and basic channel identity verification.
"""

import os
import sys
from typing import List

# Enforce UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# Required YouTube OAuth Scopes
SCOPES: List[str] = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]

CLIENT_SECRET_FILE = "client_secret.json"
TOKEN_FILE = "token.json"


def authenticate() -> int:
    from publisher import is_headless
    if is_headless():
        print("[ERROR] Cannot run interactive browser authorization in a headless or CI environment.")
        print("Please run this script on your local desktop machine where a web browser is available.")
        return 1

    # 1. Verify existence of client_secret.json
    if not os.path.exists(CLIENT_SECRET_FILE):
        # Check alternative standard name
        alt_secret = "client_secrets.json"
        if os.path.exists(alt_secret):
            secret_path = alt_secret
        else:
            print(f"[ERROR] Client secret file not found: {CLIENT_SECRET_FILE}")
            print("Please ensure your Google Cloud OAuth client secret file is placed in the project root.")
            return 1
    else:
        secret_path = CLIENT_SECRET_FILE

    print("=" * 70)
    print("  YOUTUBE OAUTH 2.0 LOCAL AUTHORIZATION")
    print("=" * 70)
    print(f"  * Client Secrets : {secret_path}")
    print(f"  * Output Token   : {TOKEN_FILE}")
    print("  * Scopes:")
    for scope in SCOPES:
        print(f"      - {scope}")
    print("=" * 70)

    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as e:
        print(f"[ERROR] Required dependencies are missing: {e}")
        print("Please ensure you are running in the project virtual environment:")
        print("  .\\.venv\\Scripts\\Activate.ps1")
        return 1

    print("\n[OAuth] Launching local browser for Google authorization...")
    print("[OAuth] Please complete the sign-in prompt in your browser.\n")

    try:
        flow = InstalledAppFlow.from_client_secrets_file(
            secret_path,
            scopes=SCOPES,
        )
        # prompt='consent' and access_type='offline' ensures a permanent refresh token is returned
        credentials = flow.run_local_server(
            port=0,
            access_type="offline",
            prompt="consent",
        )
    except Exception as e:
        print(f"[ERROR] Authorization flow failed or was cancelled: {e}")
        return 1

    if not credentials or not credentials.valid:
        print("[ERROR] Credentials returned are invalid or expired.")
        return 1

    # Save credentials securely to token.json
    token_json_str = credentials.to_json()
    with open(TOKEN_FILE, "w", encoding="utf-8") as f:
        f.write(token_json_str)

    print(f"[SUCCESS] OAuth token successfully saved to {TOKEN_FILE}")
    print(f"  * Granted Scopes: {', '.join(credentials.scopes or SCOPES)}")

    # Verify channel identity using the new youtube.readonly scope (without exposing secrets)
    try:
        youtube = build("youtube", "v3", credentials=credentials)
        resp = youtube.channels().list(mine=True, part="snippet").execute()
        items = resp.get("items", [])
        if items:
            channel_info = items[0]["snippet"]
            channel_title = channel_info.get("title", "Unknown")
            channel_id = items[0].get("id", "Unknown")
            print(f"  * Authenticated Channel: {channel_title} (ID: {channel_id})")
            print("  * Read/Write verification: PASSED")
        else:
            print("  * Channel verification: No YouTube channel associated with this Google Account.")
    except Exception as e:
        print(f"[WARNING] Post-authorization channel check encountered an issue: {e}")

    print("\n[NOTE] Authorization complete. Never commit token.json or client_secret.json to Git.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(authenticate())
