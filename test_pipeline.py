class YouTubeIngestion:
    def __init__(self, url: str, download_dir: str = "downloads", cookies_file: Optional[str] = "cookies.txt"):
        self.url = url
        self.download_dir = download_dir
        self.cookies_file = cookies_file if cookies_file and os.path.exists(cookies_file) else None
        
        self.ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "user_agent": "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Mobile Safari/537.36",
            "extractor_args": {
                "youtube": {
                    "player_client": ["android", "web"],
                    "player_skip": ["webpage", "configs"],
                }
            },
        }
        if self.cookies_file:
            self.ydl_opts["cookiefile"] = self.cookies_file