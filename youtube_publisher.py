"""YouTube Publisher Module for AI Clipper.

Handles automated YouTube Shorts publishing with metadata injection:
  - snippet.title = metadata['title']
  - snippet.description = f"{metadata['description']}\n\n{metadata['hashtags']}"
  - snippet.tags = metadata['tags']
  - snippet.categoryId = "20" (Gaming category)
  - status.privacyStatus = "public" (or configured privacy)
  - status.selfDeclaredMadeForKids = False
"""

import os
import time
from typing import Any, Dict, List, Optional

from publisher import (
    SCOPES,
    format_short_title,
    build_short_description,
    YouTubePublisher,
)

__all__ = [
    "SCOPES",
    "format_short_title",
    "build_short_description",
    "YouTubePublisher",
    "ShortUrlResult",
    "upload_short",
]

_SHARED_PUBLISHER: Optional[YouTubePublisher] = None
_LAST_UPLOAD_TIME: float = 0.0


class ShortUrlResult(str):
    """String subclass representing the YouTube Short URL with dictionary compatibility."""

    _metadata: Dict[str, Any]

    def __new__(cls, url: str, metadata: Optional[Dict[str, Any]] = None):
        obj = super().__new__(cls, url)
        obj._metadata = metadata or {}
        return obj

    @property
    def metadata(self) -> Dict[str, Any]:
        return self._metadata

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str) and key in self._metadata:
            return self._metadata[key]
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        return self._metadata.get(key, default)

    def __repr__(self) -> str:
        return f"'{str(self)}'"


def countdown_cooldown(seconds: int = 120) -> None:
    """Enforces an upload cooldown with live status updates to avoid YouTube spam triggers."""
    if seconds <= 0:
        return
    print(f"\n[Publisher] Enforcing {seconds}s cooldown between uploads to satisfy YouTube anti-spam limits...")
    for remaining in range(seconds, 0, -10):
        print(f"  * Cooldown remaining: {remaining}s...")
        time.sleep(min(10, remaining))
    print("  * Cooldown complete. Ready for next upload.\n")


def upload_short(
    video_path: str,
    metadata: dict,
    client_secrets_file: str = "client_secret.json",
    token_file: str = "token.pickle",
    privacy: str = "public",
    privacy_status: Optional[str] = None,
    cooldown_seconds: int = 120,
) -> ShortUrlResult:
    """Convenience helper to upload a Short with verified public defaults and cooldown.

    Args:
        video_path: Absolute or relative path to the 9:16 vertical MP4 video.
        metadata: Metadata dictionary with 'title', 'description', 'tags', 'hashtags'.
        client_secrets_file: Path to client_secret.json (or client_secrets.json).
        token_file: Path to token.pickle (or token.json).
        privacy: YouTube privacy status (default: 'public').
        privacy_status: Optional alias for privacy parameter.
        cooldown_seconds: Minimum cooldown between successive uploads (default: 120s).

    Returns:
        ShortUrlResult: Uploaded YouTube Short URL (e.g. 'https://youtube.com/shorts/<video_id>'),
        which also provides dictionary-like attribute access (e.g. res['id'], res['shorts_url']).
    """
    global _SHARED_PUBLISHER, _LAST_UPLOAD_TIME

    # Determine effective privacy setting (defaulting to 'public')
    effective_privacy = (privacy_status or privacy or "public").lower()

    # Enforce module-level upload cooldown across multiple shorts
    if cooldown_seconds > 0 and _LAST_UPLOAD_TIME > 0:
        elapsed = time.time() - _LAST_UPLOAD_TIME
        if elapsed < cooldown_seconds:
            wait_time = int(cooldown_seconds - elapsed) + 1
            countdown_cooldown(wait_time)

    # Initialize or reuse shared publisher instance
    if _SHARED_PUBLISHER is None:
        _SHARED_PUBLISHER = YouTubePublisher(
            client_secrets_file=client_secrets_file,
            token_file=token_file,
        )

    # Inject status privacy into metadata
    meta_copy = dict(metadata or {})
    meta_copy["privacy_status"] = effective_privacy

    result = _SHARED_PUBLISHER.upload_short(
        video_path=video_path,
        metadata=meta_copy,
        privacy_status=effective_privacy,
        cooldown_seconds=0,  # Handled at helper level
    )

    _LAST_UPLOAD_TIME = time.time()

    shorts_url = result.get("shorts_url") or f"https://youtube.com/shorts/{result.get('id')}"
    return ShortUrlResult(shorts_url, result)
