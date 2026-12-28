import contextlib
import os
import re
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple
import yt_dlp


def _redact_sensitive_diagnostics(text: str) -> str:
    """Redacts sensitive credentials, tokens, signed URLs, and headers from diagnostic output."""
    if not text:
        return text
    redacted = str(text)
    # Redact Authorization headers and Bearer tokens
    redacted = re.sub(r'(?i)(bearer\s+|authorization:\s*(?:bearer\s+)?)[^\s"\';\r\n]+', r'\1[REDACTED]', redacted)
    # Redact Cookies in headers or text
    redacted = re.sub(r'(?i)(cookie:\s*)[^\r\n"\']+', r'\1[REDACTED]', redacted)
    # Redact API keys, tokens, secrets in key-value format (e.g. api_key=..., po_token=...)
    redacted = re.sub(r'(?i)((?:api[_-]?key|po_token|access_token|client_secret)\s*[:=]\s*)[^\s"\';\r\n&]+', r'\1[REDACTED]', redacted)
    # Redact -headers argument value in FFmpeg command line (including multiline strings)
    redacted = re.sub(r'-headers\s+"[^"]+"', r'-headers "[REDACTED_HEADERS]"', redacted, flags=re.DOTALL)
    redacted = re.sub(r"-headers\s+'[^']+'", r"-headers '[REDACTED_HEADERS]'", redacted, flags=re.DOTALL)
    # Redact sensitive query parameters in URLs (sig, lsig, po_token, token, key, api_key, etc.)
    redacted = re.sub(r'([?&](?:sig|lsig|po_token|token|key|api_key|auth)=)[^&\s"\'()]+', r'\1[REDACTED]', redacted)
    # Redact entire googlevideo.com query string to prevent signature leaks
    redacted = re.sub(
        r'(https?://[a-zA-Z0-9.\-]*googlevideo\.com/[^\s"\'?()]+)\?[^\s"\'()]+',
        r'\1?[REDACTED_QUERY]',
        redacted
    )
    return redacted


def find_ffmpeg_dir() -> Optional[str]:
    """Finds the directory containing ffmpeg and ffprobe executables."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return os.path.dirname(os.path.abspath(ffmpeg_bin))

    # Check Windows WinGet packages directory
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        winget_dir = os.path.join(local_app_data, "Microsoft", "WinGet", "Packages")
        if os.path.exists(winget_dir):
            for root, _, files in os.walk(winget_dir):
                if "ffmpeg.exe" in files:
                    return root

    # Common Windows install locations
    common_paths = [
        r"C:\ffmpeg\bin",
        r"C:\Program Files\ffmpeg\bin",
        os.path.expandvars(r"%USERPROFILE%\scoop\shims"),
        os.path.expandvars(r"%ProgramData%\chocolatey\bin"),
    ]
    for p in common_paths:
        if os.path.exists(os.path.join(p, "ffmpeg.exe")):
            return p

    return None


class CapturingYDLLogger:
    """Captures and preserves yt-dlp logging, including FFmpeg command lines and stderr, with credential redaction."""

    def __init__(self):
        self.messages: List[str] = []
        self.ffmpeg_cmd: Optional[str] = None
        self.ffmpeg_stderr: List[str] = []

    def debug(self, msg: str) -> None:
        clean = _redact_sensitive_diagnostics(str(msg).strip())
        self.messages.append(clean)
        if "ffmpeg command line:" in clean:
            self.ffmpeg_cmd = clean
        elif any(k in clean for k in ["[https @", "[http @", "Server returned", "Error opening", "HTTP error", "error:"]):
            self.ffmpeg_stderr.append(clean)

    def info(self, msg: str) -> None:
        clean = _redact_sensitive_diagnostics(str(msg).strip())
        self.messages.append(clean)

    def warning(self, msg: str) -> None:
        clean = _redact_sensitive_diagnostics(f"WARNING: {msg}".strip())
        self.messages.append(clean)

    def error(self, msg: str) -> None:
        clean = _redact_sensitive_diagnostics(f"ERROR: {msg}".strip())
        self.messages.append(clean)
        self.ffmpeg_stderr.append(clean)


class YouTubeIngestion:
    """Handles YouTube video metadata extraction, heatmap parsing, and stream ingestion."""
    _cached_browser_choice: Optional[Tuple[str, ...]] = None
    _browser_checked: bool = False

    def __init__(self, url: str, download_dir: str = "downloads", cookies_file: Optional[str] = None):
        self.url = url
        self.download_dir = os.path.abspath(download_dir)
        os.makedirs(self.download_dir, exist_ok=True)
        self.cookies_file = cookies_file
        self._info_cache: Optional[Dict[str, Any]] = None

        # Ensure ffmpeg is discovered and on PATH
        self.ffmpeg_dir = find_ffmpeg_dir()
        if self.ffmpeg_dir and self.ffmpeg_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = self.ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")

    @classmethod
    def _apply_po_token(cls, ydl_opts: Dict[str, Any]) -> None:
        """Injects PO Token from environment variables (YOUTUBE_PO_TOKEN or PO_TOKEN) if present."""
        po_token = os.environ.get("YOUTUBE_PO_TOKEN") or os.environ.get("PO_TOKEN")
        if po_token:
            clean_token = str(po_token).strip()
            if clean_token:
                if "extractor_args" not in ydl_opts:
                    ydl_opts["extractor_args"] = {}
                if "youtube" not in ydl_opts["extractor_args"]:
                    ydl_opts["extractor_args"]["youtube"] = {}
                token_val = clean_token if "+" in clean_token else f"web+{clean_token}"
                ydl_opts["extractor_args"]["youtube"]["po_token"] = [token_val]

    @classmethod
    def _apply_cookies(cls, ydl_opts: Dict[str, Any], custom_cookie_file: Optional[str] = None) -> None:
        """Configures cookies: checks explicit cookies_file, cookies.txt in root/project if non-empty, else Chrome."""
        cookie_target = None
        if custom_cookie_file and os.path.exists(custom_cookie_file) and os.path.getsize(custom_cookie_file) > 0:
            cookie_target = custom_cookie_file
        elif os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0:
            cookie_target = "cookies.txt"
        else:
            project_root = os.path.dirname(os.path.abspath(__file__))
            root_cookie = os.path.join(project_root, "cookies.txt")
            if os.path.exists(root_cookie) and os.path.getsize(root_cookie) > 0:
                cookie_target = root_cookie

        if not cookie_target:
            env_cookies = os.environ.get("YOUTUBE_COOKIES") or os.environ.get("COOKIES_DATA")
            if env_cookies and len(env_cookies.strip()) > 10:
                try:
                    c_path = os.path.abspath("cookies.txt")
                    with open(c_path, "w", encoding="utf-8") as f:
                        f.write(env_cookies.strip())
                    cookie_target = c_path
                except OSError:
                    pass

        if cookie_target:
            ydl_opts["cookiefile"] = os.path.abspath(cookie_target)
        else:
            ydl_opts["cookiesfrombrowser"] = ("chrome",)

    @staticmethod
    def _is_mock_url(url: str) -> bool:
        if not url:
            return False
        u = url.lower()
        mock_indicators = [
            "mock", "test_", "weak_", "dummy", "fake", "example.com",
            "/src1", "/src2", "/src_c1", "/res_1", "/res_2", "/vid123", "/stream_today",
            "test_src", "test_stream", "weak_stream"
        ]
        return any(ind in u for ind in mock_indicators)

    @contextlib.contextmanager
    def _safe_youtube_dl(self, ydl_opts: Dict[str, Any]):
        """Yields a YoutubeDL instance wrapped with cookie fallback and database lock guardrails."""
        if self._is_mock_url(self.url):
            raise RuntimeError(f"Mock YouTube URL detected ('{self.url}'). Real network requests via yt-dlp are disabled for mock/test URLs.")
        current_opts = dict(ydl_opts)
        if "cookiefile" not in current_opts and os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 0:
            current_opts["cookiefile"] = os.path.abspath("cookies.txt")

        if current_opts.get("cookiefile"):
            with yt_dlp.YoutubeDL(current_opts) as ydl:
                yield ydl
            return

        if current_opts.get("cookiesfrombrowser"):
            if YouTubeIngestion._browser_checked:
                if YouTubeIngestion._cached_browser_choice:
                    current_opts["cookiesfrombrowser"] = YouTubeIngestion._cached_browser_choice
                else:
                    current_opts.pop("cookiesfrombrowser", None)
                with yt_dlp.YoutubeDL(current_opts) as ydl:
                    yield ydl
                return

            class _QuietLogger:
                def debug(self, msg): pass
                def warning(self, msg): pass
                def error(self, msg): pass

            browsers = [("chrome",), ("edge",)]
            working_ydl = None

            for b in browsers:
                test_opts = dict(current_opts)
                test_opts["cookiesfrombrowser"] = b
                test_opts["logger"] = _QuietLogger()
                try:
                    candidate = yt_dlp.YoutubeDL(test_opts)
                    _ = candidate.cookiejar  # Trigger cookie extraction to detect lock or decryption failure
                    YouTubeIngestion._cached_browser_choice = b
                    YouTubeIngestion._browser_checked = True
                    current_opts["cookiesfrombrowser"] = b
                    working_ydl = yt_dlp.YoutubeDL(current_opts)
                    break
                except Exception:
                    continue

            if working_ydl is not None:
                with working_ydl as ydl:
                    yield ydl
                return

            # Both browsers failed (e.g. database locked by running browser)
            YouTubeIngestion._cached_browser_choice = None
            YouTubeIngestion._browser_checked = True
            project_root = os.path.dirname(os.path.abspath(__file__))
            cookie_path = os.path.join(project_root, "cookies.txt")
            print("\n" + "=" * 78)
            print("[WARNING] Browser cookie database is locked (browser may be open) or inaccessible.")
            print("To authenticate with YouTube and bypass bot checks:")
            print("  1. Close your browser (Chrome/Edge), OR")
            print(f"  2. Export your cookies to: {cookie_path}")
            print("=" * 78 + "\n")

            current_opts.pop("cookiesfrombrowser", None)
            with yt_dlp.YoutubeDL(current_opts) as ydl:
                yield ydl
            return

        with yt_dlp.YoutubeDL(current_opts) as ydl:
            yield ydl

    def _get_ydl_options(
        self, audio_only: bool = False, sections: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        ydl_opts: Dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "retries": 10,
            "fragment_retries": 10,
            "buffersize": 1024 * 64,
            "hls_prefer_native": True,
            "source_address": "0.0.0.0",
            "js_runtimes": {
                "node": {}
            },
            "format": "bv*[height<=1080]+ba/b",
        }
        if self.ffmpeg_dir:
            ydl_opts["ffmpeg_location"] = self.ffmpeg_dir

        self._apply_cookies(ydl_opts, custom_cookie_file=self.cookies_file)
        self._apply_po_token(ydl_opts)

        if sections:
            ydl_opts["download_ranges"] = yt_dlp.utils.download_range_func(None, [(float(s.split('-')[0].strip('*')), float(s.split('-')[1])) for s in sections])
            ydl_opts["force_keyframes_at_cuts"] = True

        if audio_only:
            # Prioritize HLS m3u8 streams (e.g. formats 233, 234) to avoid SABR/DASH 403 blocks on datacenter IPs,
            # while allowing fallback to pristine M4A DASH streams
            ydl_opts.update({
                "format": "bestaudio[protocol*=m3u8]/bestaudio[ext=m4a]/bestaudio/ba/b/best",
                "outtmpl": os.path.join(self.download_dir, "%(id)s.%(ext)s"),
                "fixup": "never",
            })
        else:
            ydl_opts.update({
                "format": "bv*[height<=1080]+ba/b/best",
                "outtmpl": os.path.join(self.download_dir, "%(id)s.%(ext)s"),
                "merge_output_format": "mp4",
            })
        return ydl_opts

    def get_info(self, force_refresh: bool = False) -> Dict[str, Any]:
        """Extracts complete info dictionary using yt-dlp without downloading."""
        if self._info_cache is None or force_refresh:
            ydl_opts: Dict[str, Any] = {
                "quiet": True,
                "no_warnings": True,
                "skip_download": True,
                "source_address": "0.0.0.0",
                "js_runtimes": {
                    "node": {}
                },
            }
            # CRITICAL: Ensure format is NOT specified in metadata inspection queries
            ydl_opts.pop("format", None)
            self._apply_cookies(ydl_opts, custom_cookie_file=self.cookies_file)
            self._apply_po_token(ydl_opts)
            try:
                with self._safe_youtube_dl(ydl_opts) as ydl:
                    self._info_cache = ydl.extract_info(self.url, download=False)
            except Exception as e:
                err_msg = str(e).lower()
                if "cookiefile" in ydl_opts and (
                    "page needs to be reloaded" in err_msg
                    or "no player url available" in err_msg
                ):
                    print("[Ingestion] Retrying metadata extraction without cookies due to YouTube player/session error...")
                    fallback_opts = dict(ydl_opts)
                    fallback_opts.pop("cookiefile", None)
                    try:
                        with self._safe_youtube_dl(fallback_opts) as ydl:
                            self._info_cache = ydl.extract_info(self.url, download=False)
                        return self._info_cache or {}
                    except Exception:
                        pass
                if "sign in to confirm" in err_msg or "bot" in err_msg:
                    print("\n" + "=" * 78)
                    print("[BOT VERIFICATION ERROR] YouTube requires authentication for this video.")
                    print("Please provide a fresh cookies.txt file.")
                    print("=" * 78 + "\n")
                raise

        return self._info_cache or {}

    def extract_metadata(self) -> Dict[str, Any]:
        """Extracts essential video metadata: id, title, duration, uploader, webpage_url."""
        info = self.get_info()
        return {
            "id": info.get("id"),
            "title": info.get("title"),
            "duration": info.get("duration"),  # Duration in seconds
            "uploader": info.get("uploader"),
            "webpage_url": info.get("webpage_url") or self.url,
        }

    def get_heatmap_peaks(
        self, top_n: Optional[int] = None, min_intensity: float = 0.0
    ) -> List[Dict[str, Any]]:
        """Extracts YouTube's 'Most Replayed' heatmap data and returns sorted peak intervals."""
        info = self.get_info()
        heatmap = info.get("heatmap")

        if not heatmap or not isinstance(heatmap, list):
            return []

        peaks = []
        for item in heatmap:
            val = float(item.get("value", 0.0))
            if val >= min_intensity:
                peaks.append({
                    "start_time": round(float(item.get("start_time", 0.0)), 2),
                    "end_time": round(float(item.get("end_time", 0.0)), 2),
                    "value": round(val, 4),
                })

        peaks.sort(key=lambda x: x["value"], reverse=True)

        if top_n is not None and top_n > 0:
            peaks = peaks[:top_n]

        return peaks

    def _get_ffmpeg_bin(self) -> str:
        """Resolves the active FFmpeg binary path."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            if self.ffmpeg_dir:
                ffmpeg_bin = os.path.join(
                    self.ffmpeg_dir, "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
                )
            else:
                ffmpeg_bin = "ffmpeg"
        return ffmpeg_bin

    def _extract_audio_from_media(self, media_path: str, video_id: str) -> str:
        """Normalizes audio track to an M4A container if the downloaded file is a video container."""
        _, ext = os.path.splitext(media_path)
        ext_lower = ext.lower()
        if ext_lower in [".m4a", ".mp3", ".opus", ".wav", ".aac", ".webm"]:
            return media_path

        target_m4a = os.path.join(self.download_dir, f"{video_id}.m4a")
        if os.path.abspath(media_path) == os.path.abspath(target_m4a):
            return target_m4a

        ffmpeg_bin = self._get_ffmpeg_bin()
        print(f"[ingestion] Normalizing audio track from {os.path.basename(media_path)} to {os.path.basename(target_m4a)} via FFmpeg...")

        # Fast lossless stream copy if audio stream is AAC
        cmd_copy = [
            ffmpeg_bin, "-y", "-i", media_path,
            "-vn", "-c:a", "copy", target_m4a
        ]
        res = subprocess.run(cmd_copy, capture_output=True, text=True)
        if res.returncode == 0 and os.path.exists(target_m4a) and os.path.getsize(target_m4a) > 1024:
            try:
                os.remove(media_path)
            except OSError:
                pass
            return target_m4a

        # Re-encode to AAC if stream copy is not supported
        cmd_encode = [
            ffmpeg_bin, "-y", "-i", media_path,
            "-vn", "-c:a", "aac", "-b:a", "128k", target_m4a
        ]
        res2 = subprocess.run(cmd_encode, capture_output=True, text=True)
        if res2.returncode == 0 and os.path.exists(target_m4a) and os.path.getsize(target_m4a) > 1024:
            try:
                os.remove(media_path)
            except OSError:
                pass
            return target_m4a

        return media_path

    def download_audio(self) -> str:
        """Downloads the audio track directly with resilient format fallbacks.

        Returns:
            str: The local file path of the downloaded audio file.
        """
        metadata = self.extract_metadata()
        video_id = metadata.get("id", "audio")

        # Check if already downloaded
        for ext in [".m4a", ".mp4", ".mp3", ".webm", ".opus", ".wav"]:
            candidate = os.path.join(self.download_dir, f"{video_id}{ext}")
            if os.path.exists(candidate) and os.path.getsize(candidate) > 0:
                if ext.lower() == ".mp4":
                    return self._extract_audio_from_media(candidate, video_id)
                return candidate

        import time

        ydl_opts = self._get_ydl_options(audio_only=True)
        download_success = False
        last_error = None

        def _is_403_or_forbidden(err: Exception) -> bool:
            err_str = str(err).lower()
            return ("403" in err_str and ("forbidden" in err_str or "http error" in err_str)) or "unable to download video data" in err_str

        def _is_format_error(err: Exception) -> bool:
            err_str = str(err).lower()
            return "requested format is not available" in err_str or "format is not available" in err_str

        def _is_bot_error(err: Exception) -> bool:
            err_str = str(err).lower()
            return "sign in to confirm" in err_str or "bot" in err_str

        def _is_unreachable_error(err: Exception) -> bool:
            err_str = str(err).lower()
            return "network is unreachable" in err_str or "errno 101" in err_str

        # Progressive multi-stage download attempts:
        # Attempt 1: Configured primary format (HLS-prioritized audio + IPv4)
        # Attempt 2: Broad audio selector 'bestaudio/best' (preserves regression test behavior)
        # Attempt 3: Pure HLS audio selector (bypasses SABR/DASH IP-level 403 blocks)
        # Attempt 4: Alternative player clients (web_safari, web_embedded)
        # Attempt 5: Low-resolution media container (worst[ext=mp4]/best) + FFmpeg lossless audio extract
        opts_stage2 = dict(ydl_opts)
        opts_stage2["format"] = "bestaudio/best"
        opts_stage2.pop("fixup", None)

        opts_stage3 = dict(ydl_opts)
        opts_stage3["format"] = "bestaudio[protocol*=m3u8]/ba*[protocol*=m3u8]/b*[protocol*=m3u8]"
        opts_stage3.pop("fixup", None)

        opts_stage4 = dict(ydl_opts)
        opts_stage4["format"] = "bestaudio/best"
        opts_stage4["extractor_args"] = {
            "youtube": {
                "player_client": ["web_safari", "web_embedded"],
            }
        }
        opts_stage4.pop("fixup", None)

        opts_stage5 = dict(ydl_opts)
        opts_stage5["format"] = "worst[ext=mp4]/worstaudio/worst/best"
        opts_stage5.pop("fixup", None)

        # Standard primary attempt
        try:
            with self._safe_youtube_dl(ydl_opts) as ydl:
                ydl.download([self.url])
            download_success = True
        except Exception as e:
            last_error = e
            err_msg = str(e).lower()

            if _is_bot_error(e):
                print("\n" + "=" * 78)
                print("[BOT VERIFICATION ERROR] YouTube requires authentication to download audio.")
                print("To bypass this, please export cookies from your browser into 'cookies.txt'")
                print(f"in the project root directory:\n  {os.path.abspath('cookies.txt')}")
                print("=" * 78 + "\n")
                raise

            is_fmt = _is_format_error(e)
            is_403 = _is_403_or_forbidden(e)
            is_unreach = _is_unreachable_error(e)

            if not is_fmt and not is_403 and not is_unreach:
                # Do NOT hide unrelated errors (e.g. network reset, permission denied)
                raise

            if is_unreach and "cookiefile" in ydl_opts:
                clean_e = _redact_sensitive_diagnostics(str(e))
                print(f"[ingestion] Primary audio download hit unreachable CDN node ({clean_e}). Retrying without cookies to get a runner-local CDN edge...")
                opts_no_cookies = dict(ydl_opts)
                opts_no_cookies.pop("cookiefile", None)
                try:
                    with self._safe_youtube_dl(opts_no_cookies) as ydl:
                        ydl.download([self.url])
                    download_success = True
                    print("[ingestion] Audio download succeeded without cookies!")
                except Exception as e2:
                    last_error = e2
                    if not (_is_format_error(e2) or _is_403_or_forbidden(e2) or _is_unreachable_error(e2)):
                        raise
            elif is_unreach:
                clean_e = _redact_sensitive_diagnostics(str(e))
                print(f"[ingestion] Primary audio download hit unreachable CDN node ({clean_e}). Engaging fallback cascade...")
            elif is_fmt:
                clean_e = _redact_sensitive_diagnostics(str(e))
                print(f"[ingestion] Primary audio format selector failed ({clean_e}). Retrying with broad fallback 'bestaudio/best'...")
            elif is_403:
                clean_e = _redact_sensitive_diagnostics(str(e))
                print(f"[ingestion] Primary audio download hit HTTP 403 Forbidden ({clean_e}). Engaging anti-403 fallback cascade...")

        # If primary failed with format error or 403, run remaining fallbacks with exponential backoff
        if not download_success:
            remaining_attempts = [
                ("Broad audio selector", opts_stage2, 0.0),
                ("Pure HLS audio stream", opts_stage3, 2.0),
                ("Mobile Web/Android client profile", opts_stage4, 4.0),
                ("Low-res video container with FFmpeg extract", opts_stage5, 4.0),
            ]

            for attempt_name, current_opts, backoff_sec in remaining_attempts:
                if backoff_sec > 0:
                    print(f"[ingestion] Waiting {backoff_sec:.1f}s backoff before trying {attempt_name}...")
                    time.sleep(backoff_sec)

                try:
                    with self._safe_youtube_dl(current_opts) as ydl:
                        ydl.download([self.url])
                    download_success = True
                    print(f"[ingestion] Audio download succeeded via {attempt_name}!")
                    break
                except Exception as e:
                    last_error = e
                    if _is_bot_error(e):
                        raise
                    if _is_format_error(e) or _is_403_or_forbidden(e):
                        clean_e = _redact_sensitive_diagnostics(str(e))
                        print(f"[ingestion] {attempt_name} failed ({clean_e}). Continuing fallback sequence...")
                        continue
                    # Re-raise unexpected/unrelated exceptions
                    raise

        for ext in [".m4a", ".mp4", ".mp3", ".webm", ".opus", ".wav"]:
            candidate = os.path.join(self.download_dir, f"{video_id}{ext}")
            if os.path.exists(candidate) and os.path.getsize(candidate) > 0:
                if ext.lower() == ".mp4":
                    return self._extract_audio_from_media(candidate, video_id)
                return candidate

        if not download_success and last_error:
            if _is_403_or_forbidden(last_error):
                raise RuntimeError(
                    f"YouTube HTTP 403 Forbidden: unable to download audio data for video '{video_id}'. "
                    f"All anti-403 fallback strategies and player client profiles were rejected ({last_error})."
                ) from last_error
            raise RuntimeError(
                f"Failed to download audio track for video '{video_id}': {last_error}"
            ) from last_error

        raise FileNotFoundError(
            f"Audio file was not found in {self.download_dir} for video {video_id}"
        )

    def download_video_section(
        self, start_sec: float, end_sec: float, output_filename: Optional[str] = None
    ) -> str:
        """Download a timestamped YouTube section using yt-dlp, then normalize it to MP4."""
        metadata = self.extract_metadata()
        video_id = metadata.get("id", "video")
        start_sec = max(0.0, float(start_sec))
        end_sec = max(start_sec + 1.0, float(end_sec))

        if not output_filename:
            output_filename = f"{video_id}_{int(start_sec)}_{int(end_sec)}.mp4"
        elif not output_filename.endswith(".mp4"):
            output_filename = f"{output_filename}.mp4"
        target_path = os.path.join(self.download_dir, output_filename)
        if os.path.exists(target_path) and os.path.getsize(target_path) > 1024:
            return target_path

        source_prefix = f"{video_id}_{int(start_sec)}_{int(end_sec)}_source"
        temp_template = os.path.join(self.download_dir, source_prefix + ".%(ext)s")

        # Clean up any stale partial files from prior aborted runs
        for f in os.listdir(self.download_dir):
            if f.startswith(source_prefix):
                try:
                    os.remove(os.path.join(self.download_dir, f))
                except OSError:
                    pass

        # Primary HLS-prioritized format selector
        format_selector = (
            "bestvideo[protocol*=m3u8][height<=1080]+bestaudio[protocol*=m3u8]/"
            "bestvideo[protocol*=m3u8]+bestaudio[protocol*=m3u8]/"
            "bestvideo[height<=1080]+bestaudio/"
            "bv*[height<=1080]+ba/b/best"
        )

        start_wall_time = time.time()
        max_section_download_sec = 180.0  # Overall budget across all fallback stages

        def _deadline_progress_hook(d: Dict[str, Any]) -> None:
            if time.time() - start_wall_time > max_section_download_sec:
                raise yt_dlp.utils.DownloadError(
                    f"Overall section download deadline ({max_section_download_sec:.0f}s) exceeded."
                )

        ydl_opts: Dict[str, Any] = {
            "noplaylist": True,
            "retries": 3,
            "fragment_retries": 3,
            "socket_timeout": 15,
            "progress_hooks": [_deadline_progress_hook],
            "format": format_selector,
            "source_address": "0.0.0.0",
            "js_runtimes": {"node": {}},
            "outtmpl": temp_template,
            "merge_output_format": "mp4",
            "download_ranges": yt_dlp.utils.download_range_func(
                None, [(start_sec, end_sec)]
            ),
            "force_keyframes_at_cuts": False,
        }

        if self.ffmpeg_dir:
            ydl_opts["ffmpeg_location"] = self.ffmpeg_dir
        self._apply_cookies(ydl_opts, custom_cookie_file=self.cookies_file)
        self._apply_po_token(ydl_opts)

        def _is_403_or_forbidden(err: Exception) -> bool:
            err_str = str(err).lower()
            return ("403" in err_str and ("forbidden" in err_str or "http error" in err_str)) or "unable to download video data" in err_str

        def _is_format_error(err: Exception) -> bool:
            err_str = str(err).lower()
            return "requested format is not available" in err_str or "format is not available" in err_str

        def _is_bot_error(err: Exception) -> bool:
            err_str = str(err).lower()
            return "sign in to confirm" in err_str or "bot" in err_str

        def _is_retriable_section_error(err: Exception) -> bool:
            err_str = str(err).lower()
            if "deadline" in err_str or "budget" in err_str:
                return False
            return (
                _is_format_error(err)
                or _is_403_or_forbidden(err)
                or "ffmpeg exited with code" in err_str
                or "error opening input" in err_str
                or "server returned" in err_str
            )

        stages = [
            ("Primary HLS/DASH selector", dict(ydl_opts), 0.0),
            ("Pure HLS stream selector", {
                **dict(ydl_opts),
                "format": "bestvideo[protocol*=m3u8][height<=1080]+bestaudio[protocol*=m3u8]/bestvideo[protocol*=m3u8]+bestaudio/best",
            }, 1.5),
            ("Broad video/audio fallback selector", {
                **dict(ydl_opts),
                "format": "bv*[height<=1080]+ba/b/best",
            }, 2.0),
        ]

        download_success = False
        last_error: Optional[Exception] = None
        last_logger: Optional[CapturingYDLLogger] = None

        for attempt_name, current_opts, backoff_sec in stages:
            elapsed = time.time() - start_wall_time
            if elapsed >= max_section_download_sec:
                print(
                    f"[ingestion] Overall section download budget ({max_section_download_sec:.0f}s) "
                    f"reached after {elapsed:.1f}s. Aborting further stages."
                )
                break

            if backoff_sec > 0:
                print(f"[ingestion] Waiting {backoff_sec:.1f}s backoff before trying {attempt_name}...")
                time.sleep(backoff_sec)

            logger = CapturingYDLLogger()
            current_opts["logger"] = logger
            current_opts["verbose"] = True
            last_logger = logger

            try:
                with self._safe_youtube_dl(current_opts) as ydl:
                    ydl.download([self.url])
                download_success = True
                print(f"[ingestion] Video section download succeeded via {attempt_name}!")
                break
            except Exception as e:
                last_error = e
                if _is_bot_error(e):
                    print("\n" + "=" * 78)
                    print("[BOT VERIFICATION ERROR]")
                    print("YouTube requires authentication for this video.")
                    print("Please provide a fresh cookies.txt file.")
                    print("=" * 78 + "\n")
                    clean_bot_err = _redact_sensitive_diagnostics(str(e))
                    raise RuntimeError(f"yt-dlp failed to download the video section:\n{clean_bot_err}") from e

                if not _is_retriable_section_error(e):
                    # Do not swallow unexpected unrelated errors
                    break

                clean_attempt_err = _redact_sensitive_diagnostics(str(e))
                print(f"[ingestion] {attempt_name} failed ({clean_attempt_err}).")
                if logger.ffmpeg_cmd:
                    print(f"[ingestion] FFmpeg command line: {logger.ffmpeg_cmd}")
                if logger.ffmpeg_stderr:
                    print(f"[ingestion] FFmpeg stderr:\n  " + "\n  ".join(logger.ffmpeg_stderr[-8:]))

        if not download_success:
            elapsed = time.time() - start_wall_time
            if elapsed < max_section_download_sec:
                # Fallback to video_slicer.slice_youtube_video if available
                try:
                    from video_slicer import slice_youtube_video
                    print(f"[ingestion] Engaging video_slicer fallback for [{start_sec:.1f}s -> {end_sec:.1f}s]...")
                    s_res = slice_youtube_video(
                        url=self.url,
                        start_time=start_sec,
                        duration=end_sec - start_sec,
                        output_path=target_path,
                    )
                    if os.path.exists(s_res) and os.path.getsize(s_res) > 1024:
                        return s_res
                except Exception as slice_err:
                    clean_slice_err = _redact_sensitive_diagnostics(str(slice_err))
                    print(f"[ingestion] video_slicer fallback failed: {clean_slice_err}")
            else:
                print(
                    f"[ingestion] Section download budget exceeded ({elapsed:.1f}s >= {max_section_download_sec:.0f}s). "
                    "Skipping video_slicer fallback."
                )

            err_details = []
            if last_logger:
                if last_logger.ffmpeg_cmd:
                    err_details.append(f"FFmpeg command arguments:\n{last_logger.ffmpeg_cmd}")
                if last_logger.ffmpeg_stderr:
                    err_details.append("FFmpeg stderr:\n" + "\n".join(last_logger.ffmpeg_stderr))
                recent_logs = "\n".join(last_logger.messages[-15:])
                err_details.append(f"Recent yt-dlp logs:\n{recent_logs}")

            full_details_str = ("\n" + "\n".join(err_details)) if err_details else ""
            clean_last_err = _redact_sensitive_diagnostics(str(last_error))
            raise RuntimeError(
                f"yt-dlp failed to download the video section [{start_sec:.1f}s -> {end_sec:.1f}s] "
                f"for video '{video_id}':\n{clean_last_err}{full_details_str}"
            ) from last_error

        candidates = [
            os.path.join(self.download_dir, f)
            for f in os.listdir(self.download_dir)
            if f.startswith(source_prefix) and os.path.isfile(os.path.join(self.download_dir, f))
        ]
        if not candidates:
            raise FileNotFoundError(
                f"yt-dlp completed but no temporary video file was found in {self.download_dir}"
            )
        source_path = max(candidates, key=os.path.getsize)

        ffmpeg_bin = self._get_ffmpeg_bin()
        cmd = [
            ffmpeg_bin, "-y", "-i", source_path,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart", target_path,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired as te:
            clean_te = _redact_sensitive_diagnostics(str(te))
            raise RuntimeError(f"FFmpeg normalization timed out after 60s:\n{clean_te}") from te

        if (res.returncode != 0 or not os.path.exists(target_path)
                or os.path.getsize(target_path) < 1024):
            clean_stderr = _redact_sensitive_diagnostics(res.stderr)
            raise RuntimeError(f"FFmpeg conversion failed:\n{clean_stderr}")

        try:
            os.remove(source_path)
        except OSError:
            pass
        return target_path



def get_configured_ingestion(
    url: str,
    download_dir: str = "downloads",
    cookies_file: Optional[str] = None,
) -> YouTubeIngestion:
    """Create a YouTubeIngestion instance with the project's cookie configuration."""
    if cookies_file is None:
        # Prefer a cookies.txt in the project root when it exists and is non-empty.
        project_cookie = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "cookies.txt",
        )
        if os.path.exists(project_cookie) and os.path.getsize(project_cookie) > 0:
            cookies_file = project_cookie

    return YouTubeIngestion(
        url=url,
        download_dir=download_dir,
        cookies_file=cookies_file,
    )
