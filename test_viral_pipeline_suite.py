"""Comprehensive Test Suite for Viral Clip Selection & Auto-Upload System.

Validates:
1. Empirical channel profile loading & benchmarks
2. Viral potential 0-100 scoring with multi-factor breakdown and context penalty
3. Dynamic duration selection & hook onset optimization
4. Curiosity-driven title generation (3 candidates, 35-65 chars, no subtitle copying)
5. Quality gate & anti-cannibalization filtering
6. Feedback loop & velocity milestone detection
"""

import unittest
from channel_profile import load_channel_profile
from viral_detector import (
    calculate_heuristic_viral_score,
    find_optimal_hook_start,
    optimize_clip_duration,
)
from title_generator import (
    generate_heuristic_titles,
    score_title_candidate,
    select_best_title,
)
from quality_gate import QualityGate
from feedback_loop import load_learning_db


class TestViralPipelineSuite(unittest.TestCase):

    def test_channel_profile_benchmarks(self):
        """Verify the empirical channel profile reflects real channel performance."""
        prof = load_channel_profile()
        self.assertIn("benchmarks", prof)
        self.assertGreaterEqual(prof.get("videos_over_1k", 0), 20)
        self.assertGreaterEqual(prof["benchmarks"].get("max_views", 0), 20000)
        self.assertTrue(len(prof.get("winning_patterns", [])) >= 4)
        self.assertTrue(len(prof.get("anti_patterns", [])) >= 4)

    def test_high_potential_moment_scoring(self):
        """Top-performing transcript (Farlands debate / $150B troll / Ben panic) must score high (>= 75)."""
        top_transcript = (
            "$1.50 billion?! Did someone do that? Did someone buy all the cyan glass panes "
            "on the auction because they knew Wosux was gonna buy some and made it cost 150 bill?! "
            "Who was it?! Who agrees that was genius?!"
        )
        result = calculate_heuristic_viral_score(
            transcript_text=top_transcript,
            duration=25.0,
            audio_spike_count=2,
            has_heatmap=True,
            heatmap_val=0.85,
        )
        score = result["viral_score"]
        breakdown = result["breakdown"]
        self.assertGreaterEqual(score, 75.0, f"Expected >= 75 for top viral clip, got {score}")
        self.assertGreaterEqual(breakdown["hook_strength"], 15.0)
        self.assertGreaterEqual(breakdown["payoff_strength"], 14.0)
        self.assertEqual(breakdown["context_penalty"], 0.0)

    def test_low_potential_anti_pattern_penalty(self):
        """Anti-pattern transcript (stream downtime / server maintenance) must be heavily penalized (< 50)."""
        low_transcript = (
            "Hello everybody, hello and low. Um, alright y'all. Asked what's wrong with donut SMP... "
            "server is down, danger is working on it for the last couple hours... I'm doing a meme."
        )
        result = calculate_heuristic_viral_score(
            transcript_text=low_transcript,
            duration=25.0,
            audio_spike_count=0,
            has_heatmap=False,
            heatmap_val=0.0,
        )
        score = result["viral_score"]
        breakdown = result["breakdown"]
        self.assertLess(score, 50.0, f"Expected < 50 for downtime clip, got {score}")
        self.assertGreater(breakdown["context_penalty"], 0.0)

    def test_dynamic_duration_ranges(self):
        """Verifies duration is not forced into rigid 25s, but sizes dynamically (15-25s, 25-40s, 40-60s)."""
        words_punchy = [
            {"word": "Watch", "start": 0.0, "end": 0.5},
            {"word": "this", "start": 0.6, "end": 1.0},
            {"word": "clutch", "start": 1.1, "end": 18.0},
        ]
        # Punchy category
        s_p, e_p = optimize_clip_duration(0.0, 18.0, words_punchy, target_category="punchy")
        self.assertTrue(16.0 <= (e_p - s_p) <= 26.0)

        words_deep = [
            {"word": "Watch", "start": 0.0, "end": 0.5},
            {"word": "this", "start": 0.6, "end": 1.0},
            {"word": "clutch", "start": 1.1, "end": 18.0},
            {"word": "story", "start": 25.0, "end": 48.0},
        ]
        # Deep story category
        s_d, e_d = optimize_clip_duration(0.0, 48.0, words_deep, target_category="deep_story")
        self.assertTrue(35.0 <= (e_d - s_d) <= 58.0)

    def test_curiosity_driven_title_generation(self):
        """Verify 3 candidates generated, optimal length 35-65 chars, no raw subtitle copying."""
        sample_transcript = "Farlands just capture the soul of Minecraft way more than an animated blue wall. Who agrees?"
        candidates = generate_heuristic_titles(sample_transcript)
        self.assertEqual(len(candidates), 3)

        for c in candidates:
            title = c["title"]
            # Length target approx 35-65 characters
            self.assertTrue(25 <= len(title) <= 70, f"Title length out of range: {len(title)} ('{title}')")
            # Should not simply copy the raw transcript
            self.assertNotEqual(title.lower().strip(), sample_transcript.lower().strip())
            # Should contain an emoji
            has_emoji = any(char in title for char in ["💀", "🔥", "😱", "🤯", "😂", "👀", "😈", "⚡", "🗿", "🚨", "🥶", "😭"])
            self.assertTrue(has_emoji, f"Expected emoji in title: {title}")

        best_title, all_cands = select_best_title(sample_transcript)
        self.assertTrue(len(best_title) > 0)
        self.assertEqual(len(all_cands), 3)

    def test_quality_gate_threshold_and_anticannibalization(self):
        """Quality gate must reject low scores and enforce anti-cannibalization between close clips."""
        qgate = QualityGate(min_viral_score=75.0, min_time_gap_seconds=60.0)

        clip1 = {
            "clip_start": 100.0,
            "clip_end": 130.0,
            "viral_score": 88.0,
            "title": "DrDonut Was NOT Ready For This 💀",
            "specific_interest_reason": "Unexpected fatal server trap catches streamer off guard",
        }
        # Clip 2 is only 20s away from Clip 1 (cannibalization!)
        clip2_too_close = {
            "clip_start": 120.0,
            "clip_end": 150.0,
            "viral_score": 82.0,
            "title": "He Really Thought This Would Work 😈",
            "specific_interest_reason": "Player attempts sneaky counter attack against enemy base",
        }
        # Clip 3 is far enough away and high score
        clip3_valid = {
            "clip_start": 350.0,
            "clip_end": 380.0,
            "viral_score": 85.0,
            "title": "The Plan Was Perfect... Until This Happened 🔥",
            "specific_interest_reason": "Genius trident deflection strategy works perfectly in battle",
        }
        # Clip 4 has low score
        clip4_low_score = {
            "clip_start": 700.0,
            "clip_end": 730.0,
            "viral_score": 62.0,
            "title": "Streamer Moments Today 🗿",
            "specific_interest_reason": "Streamer checks inventory items while waiting for respawn",
        }

        approved, rejected = qgate.filter_and_rank_candidates(
            [clip1, clip2_too_close, clip3_valid, clip4_low_score],
            max_shorts=5,
        )

        approved_starts = [c["clip_start"] for c in approved]
        self.assertIn(100.0, approved_starts)
        self.assertIn(350.0, approved_starts)
        self.assertNotIn(120.0, approved_starts)  # Rejected due to cannibalization
        self.assertNotIn(700.0, approved_starts)  # Rejected due to low score
        self.assertEqual(len(approved), 2)
        self.assertEqual(len(rejected), 2)

    def test_learning_database_structure(self):
        """Verifies learning database records milestone metrics."""
        db = load_learning_db()
        self.assertIn("tracked_videos", db)
        self.assertIn("velocity_insights", db)
        self.assertIn("feature_correlations", db)

    def test_learned_adaptive_adjustment(self):
        """Verifies adaptive layer calculates bounded adjustments and enforces production guardrails."""
        from viral_detector import calculate_learned_adaptive_adjustment

        prof = {
            "total_uploads_analyzed": 85,
            "benchmarks": {"fast_velocity_count": 3},
            "winning_patterns": [
                {"category": "MINECRAFT_DEBATE_OR_FEATURE"},
                {"category": "SMP_SCAM_OR_ECONOMY_TROLL"},
            ],
        }

        # 1. Winning pattern match (Farlands debate) inside optimal duration (25s)
        adj1 = calculate_learned_adaptive_adjustment(
            transcript_text="The Farlands soul of Minecraft is real. Who agrees?",
            duration=25.0,
            channel_profile=prof,
        )
        self.assertGreater(adj1["adjustment"], 0.0)
        self.assertLessEqual(adj1["adjustment"], 3.5)

        # 2. Bounded constraint: adjustment can never exceed +/- 3.5
        adj_extreme = calculate_learned_adaptive_adjustment(
            transcript_text="Farlands who agrees 150 billion dollars scam what happened to butterfly effect",
            duration=24.0,
            channel_profile=prof,
        )
        self.assertEqual(adj_extreme["adjustment"], 3.3)
        self.assertLessEqual(adj_extreme["adjustment"], 3.5)

        # 3. Guardrail: Low-quality clip (base < 75) cannot be boosted to production (>= 80)
        res_low = calculate_heuristic_viral_score(
            transcript_text="Stream downtime and maintenance working on it. Farlands who agrees?",
            duration=25.0,
            channel_profile=prof,
        )
        self.assertLess(res_low["viral_score"], 80.0)


class TestIngestionFormatRobustness(unittest.TestCase):
    """Regression test verifying yt-dlp format selection robustness & graceful fallback."""

    def test_audio_format_selector_has_broad_fallback(self):
        """The audio format selector must not require a single unavailable format."""
        from ingestion import YouTubeIngestion
        ingestion = YouTubeIngestion(url="https://www.youtube.com/watch?v=mock_video")
        opts = ingestion._get_ydl_options(audio_only=True)
        fmt = opts.get("format", "")

        # Must not be hardcoded to a single format ID
        self.assertNotIn("140/bestaudio", fmt)
        self.assertNotIn("ba[abr<=64]/ba/bestaudio", fmt)

        # Must have fallback to generic streams (/b or /best)
        self.assertTrue(
            "/b" in fmt or "/best" in fmt,
            f"Audio format selector '{fmt}' lacks generic stream fallback (/b or /best)"
        )

    def test_download_audio_fallback_on_format_unavailable(self):
        """If primary download raises 'Requested format is not available', fallback engages and succeeds."""
        import tempfile
        import os
        from unittest.mock import patch, MagicMock
        from ingestion import YouTubeIngestion
        import yt_dlp

        with tempfile.TemporaryDirectory() as tmpdir:
            ingestion = YouTubeIngestion(
                url="https://www.youtube.com/watch?v=mock_video",
                download_dir=tmpdir,
            )

            # Mock metadata extraction so we don't hit YouTube
            ingestion.extract_metadata = MagicMock(return_value={"id": "mock_video", "title": "Mock Video"})

            call_count = 0
            mock_file_path = os.path.join(tmpdir, "mock_video.m4a")

            class MockYDLContext:
                def __init__(self, opts):
                    self.opts = opts
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    pass
                def download(self, urls):
                    nonlocal call_count
                    call_count += 1
                    if call_count == 1:
                        # Primary attempt fails with the exact YouTube format error
                        raise yt_dlp.utils.DownloadError(
                            "ERROR: [youtube] mock_video: Requested format is not available. "
                            "Use --list-formats for a list of available formats"
                        )
                    # Second attempt (fallback) succeeds by creating dummy audio file
                    with open(mock_file_path, "wb") as f:
                        f.write(b"MOCK_AUDIO_DATA_VALID_HEADER" * 50)

            with patch.object(ingestion, "_safe_youtube_dl", side_effect=MockYDLContext):
                result_path = ingestion.download_audio()

            # Verifications:
            # 1. Exactly 2 attempts (primary + fallback)
            self.assertEqual(call_count, 2, "Expected primary attempt followed by fallback attempt")
            # 2. Returned path exists and is the expected file
            self.assertTrue(os.path.exists(result_path))
            self.assertEqual(os.path.abspath(result_path), os.path.abspath(mock_file_path))

    def test_download_audio_does_not_mask_unrelated_errors(self):
        """Unrelated exceptions (e.g. network timeout) must be raised immediately, not masked."""
        import tempfile
        from unittest.mock import patch, MagicMock
        from ingestion import YouTubeIngestion

        with tempfile.TemporaryDirectory() as tmpdir:
            ingestion = YouTubeIngestion(
                url="https://www.youtube.com/watch?v=mock_video",
                download_dir=tmpdir,
            )
            ingestion.extract_metadata = MagicMock(return_value={"id": "mock_video", "title": "Mock Video"})

            class MockErrorYDL:
                def __enter__(self): return self
                def __exit__(self, *args): pass
                def download(self, urls):
                    raise ConnectionResetError("Remote server closed connection unexpectedly")

            with patch.object(ingestion, "_safe_youtube_dl", return_value=MockErrorYDL()):
                with self.assertRaises(ConnectionResetError):
                    ingestion.download_audio()


if __name__ == "__main__":
    unittest.main()
