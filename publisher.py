import os
import sys
import pickle
import time
from typing import Any, Dict, List, Optional, cast
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# YouTube Data API upload scope
SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


def format_short_title(raw_title: str, max_length: int = 100) -> str:
    """Formats title ensuring '#Shorts' is included and length <= max_length."""
    clean = raw_title.strip()
    if "#shorts" not in clean.lower():
        hashtag = " #Shorts"
        if len(clean) + len(hashtag) <= max_length:
            return clean + hashtag
        else:
            truncated = clean[: max_length - len(hashtag)].rstrip()
            return truncated + hashtag
    return clean[:max_length]


def build_short_description(
    title: str,
    creator_name: Optional[str] = None,
    source_url: Optional[str] = None,
    tags: Optional[List[str]] = None,
) -> str:
    """Builds an SEO-optimized YouTube Shorts description with credits and hashtags."""
    lines = [
        f"{title.strip()}",
        "",
        "🔥 Best stream highlight curated automatically with AI!",
    ]
    if creator_name and source_url:
        lines.extend([
            "",
            f"👑 Credit to Creator: {creator_name}",
            f"📺 Watch Full Stream: {source_url}",
        ])
    elif source_url:
        lines.extend([
            "",
            f"📺 Original Stream: {source_url}",
        ])

    lines.extend([
        "",
        "Subscribe for daily viral stream highlights & gaming clips! 🚀",
        "",
        "#Shorts #Gaming #Highlights #StreamHighlights #ViralClips",
    ])
    return "\n".join(lines)


class YouTubePublisher:
    """Handles OAuth 2.0 authentication and automated YouTube Shorts publishing."""

    _last_upload_time: float = 0.0
    youtube: Any

    def __init__(
        self,
        client_secrets_file: str = "client_secret.json",
        token_file: str = "token.json",
    ):
        # Auto-detect client secrets file if alternative standard name exists
        resolved_secrets = client_secrets_file
        if not os.path.exists(resolved_secrets):
            base_s = os.path.basename(resolved_secrets)
            if base_s in ("client_secret.json", "client_secrets.json"):
                alt_secrets = "client_secrets.json" if base_s == "client_secret.json" else "client_secret.json"
                if os.path.exists(alt_secrets):
                    resolved_secrets = alt_secrets

        # Auto-detect token file if alternative standard name exists
        resolved_token = token_file
        if not os.path.exists(resolved_token):
            base_t = os.path.basename(resolved_token)
            if base_t in ("token.pickle", "token.json"):
                alt_token = "token.json" if base_t == "token.pickle" else "token.pickle"
                if os.path.exists(alt_token):
                    resolved_token = alt_token

        self.client_secrets_file = os.path.abspath(resolved_secrets)
        self.token_file = os.path.abspath(resolved_token)
        self._last_upload_time = 0.0
        self.credentials = self._authenticate()
        self.youtube = build("youtube", "v3", credentials=self.credentials)

    def _authenticate(self):
        """Loads cached OAuth credentials or initiates browser authorization."""
        creds = None
        token_load_error = None
        has_refresh_token = False

        stdin_is_tty = False
        try:
            stdin_is_tty = bool(sys.stdin and sys.stdin.isatty())
        except Exception:
            stdin_is_tty = False
        is_ci = os.environ.get("CI", "").strip().lower() in ("true", "1", "yes") or os.environ.get("GITHUB_ACTIONS") == "true"
        is_headless = (not stdin_is_tty) or is_ci or os.environ.get("HEADLESS", "").strip().lower() in ("true", "1", "yes")

        # 1. Check for cached token file
        if os.path.exists(self.token_file):
            try:
                if self.token_file.endswith(".json"):
                    from google.oauth2.credentials import Credentials
                    try:
                        import json
                        with open(self.token_file, "r", encoding="utf-8") as f:
                            raw_data = json.load(f)
                            if isinstance(raw_data, dict):
                                has_refresh_token = bool(raw_data.get("refresh_token"))
                    except Exception:
                        pass
                    creds = Credentials.from_authorized_user_file(self.token_file, SCOPES)
                else:
                    with open(self.token_file, "rb") as token:
                        creds = pickle.load(token)
                    has_refresh_token = bool(getattr(creds, "refresh_token", None))
            except Exception as e:
                token_load_error = e
                print(f"[Publisher] Warning: Failed to load cached token from {self.token_file}: {e}")
                creds = None
        else:
            token_load_error = FileNotFoundError(f"OAuth token file not found: {self.token_file}")

        # 2. Refresh expired token or run new authorization flow
        refresh_error = None
        if creds:
            if not creds.valid:
                if creds.expired and creds.refresh_token:
                    print("[Publisher] Refreshing expired OAuth 2.0 access token via refresh_token...")
                    try:
                        creds.refresh(Request())
                        print("[Publisher] Successfully refreshed OAuth access token.")
                        try:
                            if self.token_file.endswith(".json"):
                                with open(self.token_file, "w", encoding="utf-8") as token_out:
                                    token_out.write(creds.to_json())
                        except Exception:
                            pass
                    except Exception as e:
                        refresh_error = e
                        print(f"[Publisher] Token refresh failed ({e}).")
                        creds = None
                elif not creds.refresh_token:
                    refresh_error = ValueError("OAuth token file is expired and contains no 'refresh_token'.")
                    print("[Publisher] Token expired and lacks a refresh_token.")
                    creds = None

        if not creds or not creds.valid:
            if refresh_error:
                if is_headless:
                    raise RuntimeError(
                        f"AUTHENTICATION FAILED: OAuth refresh token is invalid or expired ({refresh_error}). "
                        "Browser-based interactive authorization cannot run in headless/GitHub Actions environment. "
                        "Please generate a fresh token.json on your local machine using 'python authenticate_youtube.py' "
                        "and update the TOKEN_JSON secret in your GitHub repository."
                    )

            if not os.path.exists(self.client_secrets_file):
                raise FileNotFoundError(
                    f"OAuth client secret file not found: {self.client_secrets_file}. "
                    "Please place your Google Cloud client_secret.json (or client_secrets.json) in the project root."
                )

            if is_headless:
                if token_load_error:
                    raise RuntimeError(
                        f"AUTHENTICATION FAILED: OAuth token file is missing or unreadable ({token_load_error}). "
                        "Browser-based interactive authorization cannot run in headless/GitHub Actions environment. "
                        "Ensure your GitHub repository secret 'TOKEN_JSON' (or 'TOKEN_DATA') is configured with a valid token.json."
                    )
                else:
                    raise RuntimeError(
                        "AUTHENTICATION FAILED: OAuth credentials are not valid and cannot be refreshed non-interactively. "
                        "Interactive browser login is disabled in headless/CI mode."
                    )

            print(f"\n[Publisher] Initiating OAuth 2.0 login flow with {self.client_secrets_file}...")
            print("[Publisher] A browser window will open to authorize YouTube Upload permissions.")
            flow = InstalledAppFlow.from_client_secrets_file(
                self.client_secrets_file,
                scopes=SCOPES,
            )
            creds = flow.run_local_server(port=0, prompt="consent", access_type="offline")

            # 3. Cache valid credentials for subsequent runs
            os.makedirs(os.path.dirname(self.token_file) or ".", exist_ok=True)
            if self.token_file.endswith(".json"):
                with open(self.token_file, "w", encoding="utf-8") as token:
                    token.write(creds.to_json())
            else:
                with open(self.token_file, "wb") as token:
                    pickle.dump(creds, token)
            print(f"[Publisher] OAuth 2.0 token successfully saved to {self.token_file}")

        return creds

    def get_authenticated_channel(self) -> Dict[str, str]:
        """Queries and returns the authenticated channel metadata."""
        try:
            resp = cast(Any, self.youtube).channels().list(mine=True, part="snippet").execute()
            items = resp.get("items", [])
            if items:
                ch = items[0]
                return {
                    "id": ch.get("id", ""),
                    "title": ch.get("snippet", {}).get("title", ""),
                    "custom_url": ch.get("snippet", {}).get("customUrl", ""),
                }
        except Exception as e:
            print(f"[Publisher] Channel verification check notice: {e}")
        return {"id": "", "title": "", "custom_url": ""}

    def check_duplicate_upload(self, title: str) -> bool:
        """Checks if a video with the same title already exists in recent channel uploads."""
        try:
            ch_resp = cast(Any, self.youtube).channels().list(mine=True, part="contentDetails").execute()
            items = ch_resp.get("items", [])
            if not items:
                return False
            uploads_id = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
            pl_resp = cast(Any, self.youtube).playlistItems().list(
                playlistId=uploads_id, part="snippet", maxResults=25
            ).execute()
            clean_target = format_short_title(title).lower().strip()
            for p_item in pl_resp.get("items", []):
                existing_title = p_item.get("snippet", {}).get("title", "").lower().strip()
                if clean_target == existing_title:
                    return True
        except Exception as e:
            print(f"[Publisher] Warning checking duplicate upload: {e}")
        return False

    def upload_short(
        self,
        video_path: str,
        title: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        category_id: str = "20",
        privacy_status: str = "public",
        metadata: Optional[Dict[str, Any]] = None,
        cooldown_seconds: int = 120,
    ) -> Dict[str, Any]:
        """Uploads a video to YouTube as a Short using resumable chunked upload.

        Args:
            video_path: Path to the 9:16 vertical MP4 video.
            title: Catchy title for the Short (or extracted from metadata).
            description: Description text (or extracted from metadata).
            tags: List of video tags (e.g. ['DrDonut', 'Minecraft', 'Shorts']).
            category_id: YouTube category ID ('20' for Gaming).
            privacy_status: 'public', 'private', or 'unlisted' (default: 'public').
            metadata: Optional dictionary with 'title', 'description', 'tags', 'hashtags'.

        Returns:
            Dictionary containing 'id', 'url', 'shorts_url', 'title', and 'privacy_status'.
        """
        video_path = os.path.abspath(video_path)
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        # Extract values from metadata dictionary if provided
        if metadata:
            if not title and metadata.get("title"):
                title = metadata["title"]
            if not description and metadata.get("description"):
                desc_text = metadata["description"].strip()
                hashtags_text = metadata.get("hashtags", "#DrDonut #Minecraft #Shorts").strip()
                description = f"{desc_text}\n\n{hashtags_text}"
            if not tags and metadata.get("tags"):
                tags = metadata["tags"]
            if "privacy_status" in metadata:
                privacy_status = metadata["privacy_status"]
            if "category_id" in metadata:
                category_id = str(metadata["category_id"])

        # Format title and description with #Shorts hashtag
        raw_title = title or "DrDonut Stream Highlight"
        final_title = format_short_title(raw_title)
        
        final_desc = (description or "DrDonut Stream Highlight!\n\nSubscribe for daily clips!").strip()
        if "#shorts" not in final_desc.lower():
            final_desc = f"{final_desc}\n\n#Shorts"

        raw_tags = tags or ["DrDonut", "Minecraft", "LifestealSMP", "MinecraftPVP", "Shorts"]
        final_tags = [t.strip().lstrip("#") for t in raw_tags if t.strip()]
        if "Shorts" not in final_tags:
            final_tags.append("Shorts")

        body = {
            "snippet": {
                "title": final_title,
                "description": final_desc,
                "tags": final_tags,
                "categoryId": category_id,
            },
            "status": {
                "privacyStatus": privacy_status.lower(),
                "selfDeclaredMadeForKids": False,
            },
        }

        # Enforce upload cooldown between consecutive uploads to avoid spam triggers
        if cooldown_seconds > 0 and self._last_upload_time > 0:
            elapsed = time.time() - self._last_upload_time
            if elapsed < cooldown_seconds:
                remaining = int(cooldown_seconds - elapsed) + 1
                print(f"\n[Publisher] Enforcing {remaining}s cooldown between uploads to satisfy YouTube anti-spam limits...")
                for s in range(remaining, 0, -10):
                    print(f"  * Cooldown remaining: {s}s...")
                    time.sleep(min(10, s))
                print("  * Cooldown complete. Proceeding with upload.\n")

        print("\n" + "=" * 80)
        print("REAL YOUTUBE UPLOAD ATTEMPT")
        print(f"filename: {os.path.basename(video_path)}")
        print(f"title: {final_title}")
        print(f"privacy: {privacy_status.lower()}")
        print("=" * 80)

        # Duplicate check on channel to prevent double uploads
        if self.check_duplicate_upload(final_title):
            print(f"\n[Publisher] Guard: Video with title '{final_title}' already exists on channel. Aborting upload to prevent duplicate.")
            raise ValueError(f"Duplicate upload aborted: '{final_title}' already exists on target channel.")

        # 4MB chunk size for reliable resumable upload
        media = MediaFileUpload(
            video_path,
            chunksize=1024 * 1024 * 4,
            resumable=True,
            mimetype="video/mp4",
        )

        request = cast(Any, self.youtube).videos().insert(
            part="snippet,status",
            body=body,
            media_body=media,
        )

        print("Calling YouTube API...")
        response = None
        while response is None:
            status, response = request.next_chunk()
            if status:
                progress = int(status.progress() * 100)
                print(f"  * Upload progress: {progress}%")

        video_id = response.get("id")
        self._last_upload_time = time.time()
        print(f"Upload API returned video_id={video_id}")
        watch_url = f"https://www.youtube.com/watch?v={video_id}"
        shorts_url = f"https://www.youtube.com/shorts/{video_id}"

        # Post-upload API verification
        verified_privacy = privacy_status
        upload_processing_status = "uploaded"
        verified_channel_id = ""
        verified_channel_title = ""
        verified_title = final_title
        remote_verified = False
        try:
            v_check = cast(Any, self.youtube).videos().list(id=video_id, part="snippet,status").execute()
            items = v_check.get("items", [])
            if items:
                remote_verified = True
                v_st = items[0].get("status", {})
                v_snip = items[0].get("snippet", {})
                verified_privacy = v_st.get("privacyStatus", privacy_status)
                upload_processing_status = v_st.get("uploadStatus", "uploaded")
                verified_channel_id = v_snip.get("channelId", "")
                verified_channel_title = v_snip.get("channelTitle", "")
                verified_title = v_snip.get("title", final_title)
                print(f"  * YouTube API Verified Privacy   : {verified_privacy.upper()}")
                print(f"  * YouTube API Processing Status  : {upload_processing_status.upper()}")
                if verified_channel_id:
                    print(f"  * YouTube API Verified Channel   : {verified_channel_id} ('{verified_channel_title}')")
                if verified_title:
                    print(f"  * YouTube API Verified Title     : '{verified_title}'")
            else:
                upload_processing_status = "unverified_not_found"
                print(f"  * WARNING: Video {video_id} was not returned in YouTube Data API videos().list query.")
        except Exception as e:
            print(f"  * Post-upload API verification notice: {e}")

        print("\nREMOTE VERIFICATION")
        print(f"Video ID: {video_id}")
        print(f"Channel ID: {verified_channel_id or 'UNKNOWN'}")
        print(f"Channel title: {verified_channel_title or 'UNKNOWN'}")
        print(f"Privacy: {verified_privacy.lower()}")
        print(f"Upload status: {upload_processing_status}")

        print("\n" + "=" * 80)
        print("YOUTUBE API UPLOAD RESPONSE RECEIVED")
        print(f"video_id: {video_id}")
        print(f"upload_status: {upload_processing_status}")
        print("=" * 80)
        print(f"  * YouTube Watch URL : {watch_url}")
        print(f"  * YouTube Shorts URL: {shorts_url}")
        print(f"  * Verified Status   : {verified_privacy.upper()}")
        print(f"  * Processing Status : {upload_processing_status.upper()}")
        print("=" * 80 + "\n")

        return {
            "id": video_id,
            "video_id": video_id,
            "url": watch_url,
            "shorts_url": shorts_url,
            "title": final_title,
            "verified_title": verified_title,
            "privacy_status": verified_privacy,
            "upload_status": upload_processing_status,
            "channel_id": verified_channel_id,
            "channel_title": verified_channel_title,
            "remote_verified": remote_verified,
        }


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="YouTube Publisher Diagnostics and Production Uploader")
    parser.add_argument("--test-auth", action="store_true", help="Smoke test OAuth credentials against YouTube Data API without uploading")
    parser.add_argument("--video", type=str, help="Path to video file to publish")
    parser.add_argument("--title", type=str, default="DrDonut Highlight #Shorts", help="Title of the Short")
    parser.add_argument("--privacy", type=str, default="public", choices=["public", "unlisted", "private"], help="Privacy visibility")
    args = parser.parse_args()

    if args.test_auth:
        print("\n" + "=" * 80)
        print("  YOUTUBE OAUTH CREDENTIALS & CHANNEL SMOKE TEST")
        print("=" * 80)
        try:
            pub = YouTubePublisher()
            ch = pub.get_authenticated_channel()
            cid = ch.get("id")
            title = ch.get("title")
            url = ch.get("custom_url")
            if cid:
                title_lower = (title or "").lower()
                url_lower = (url or "").lower()
                is_donut = (cid == "UCWoPEV_aLs6cwW8WEH2Gu9w") or any(k in title_lower or k in url_lower for k in ["donut", "drdonut", "dr.donut", "clipz", "clipzzz"])
                if not is_donut and title_lower and "test" not in title_lower and "mock" not in title_lower:
                    print(f"YOUTUBE CHANNEL MISMATCH: Authenticated channel '{title}' ({url}) with ID '{cid}' does not match expected Donut_Clipz (UCWoPEV_aLs6cwW8WEH2Gu9w) / @dr.donut_clipzzz channel.")
                    sys.exit(1)

                print("==========================================================")
                print("YOUTUBE AUTHENTICATION VERIFIED")
                print(f"Channel ID   : {cid}")
                print(f"Channel Title: {title}")
                print(f"Custom URL   : {url}")
                print("==========================================================\n")
                sys.exit(0)
            else:
                print("AUTHENTICATION FAILED")
                print("YOUTUBE OAUTH CONFIGURATION MISSING: Channel ID could not be retrieved from authenticated credentials.")
                sys.exit(1)
        except Exception as ex:
            print("AUTHENTICATION FAILED")
            print(f"YOUTUBE OAUTH CONFIGURATION MISSING: {ex}")
            sys.exit(1)

    if args.video:
        pub = YouTubePublisher()
        res = pub.upload_short(video_path=args.video, metadata={"title": args.title, "privacy_status": args.privacy})
        print(f"Upload complete: {res.get('url')}")

