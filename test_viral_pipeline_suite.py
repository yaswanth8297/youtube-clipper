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
from unittest.mock import patch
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

    def test_word_count_above_80_does_not_collapse_to_silence_fallback(self):
        """Regression test: word count > 80 must receive the dialogue baseline (6.2/10),
        not collapse to the 5.0 silence fallback score."""
        # 100+ word dialogue without specific situation keywords
        words_100 = (
            "We were looking around the area trying to figure out what was happening here. "
            "Nobody knew what they were doing and we kept checking everything we could see. "
            "It was completely silent for a moment and then someone spoke up and said they noticed something strange. "
            "We followed them down the path toward the marker and saw that the items were moved around again. "
            "How could someone even move that without being noticed by everyone else standing right here? "
            "There must have been another way that they came into the building without using the front door."
        )
        self.assertGreater(len(words_100.split()), 80)
        res = calculate_heuristic_viral_score(
            transcript_text=words_100,
            duration=30.0,
            audio_spike_count=1,
        )
        breakdown = res["breakdown"]
        self.assertEqual(breakdown["standalone_understanding"], 6.2)
        self.assertIn("standalone_reason", breakdown)
        self.assertIn("6.2/10", breakdown["standalone_reason"])

    def test_word_count_below_15_assigns_silence_fallback(self):
        """Transcripts with < 15 words and no situation cues correctly receive the 5.0 fallback floor."""
        short_words = "Yeah, haha, wait."
        self.assertLess(len(short_words.split()), 15)
        res = calculate_heuristic_viral_score(
            transcript_text=short_words,
            duration=20.0,
            audio_spike_count=2,
        )
        breakdown = res["breakdown"]
        self.assertEqual(breakdown["standalone_understanding"], 5.0)
        self.assertIn("5.0/10", breakdown["standalone_reason"])

    def test_minecraft_situation_cues_ground_standalone_score(self):
        """Newly recognized Minecraft & Lifesteal cues ('totem', 'nether roof', 'unraided base') ground standalone score >= 7.5."""
        cues_transcript = (
            "Look at him, he popped his totem instantly during the fight. "
            "We found an unraided base on the nether roof with so many resources!"
        )
        res = calculate_heuristic_viral_score(
            transcript_text=cues_transcript,
            duration=25.0,
            audio_spike_count=1,
        )
        breakdown = res["breakdown"]
        self.assertGreaterEqual(breakdown["standalone_understanding"], 8.0)
        self.assertTrue(len(breakdown["matched_situation_cues"]) >= 2)

    def test_transcript_to_candidate_alignment_with_buffer(self):
        """Regression test: verifies candidate audio slice offsets are correctly preserved in stream time."""
        from llm_curator import extract_transcript_in_window

        # Candidate is at 1958.0s stream time
        cand_start = 1948.0
        cand_end = 1976.0
        slice_start = 1933.0  # 15s buffer before cand_start

        # Whisper outputs local timestamps relative to sliced file: [15.0s -> 20.0s]
        mock_slice_segments = [
            {"start": 15.0, "end": 20.0, "text": "What is he trying to craft?", "words": [{"word": "What", "start": 15.0, "end": 15.4}]},
            {"start": 21.0, "end": 27.0, "text": "He found an unraided base", "words": [{"word": "He", "start": 21.0, "end": 21.3}]},
        ]

        # transcribe_candidate_context_audio offsets segments by slice_start
        aligned_segments = []
        for s in mock_slice_segments:
            aligned_segments.append({
                "start": round(s["start"] + slice_start, 2),
                "end": round(s["end"] + slice_start, 2),
                "text": s["text"],
                "words": [{"word": w["word"], "start": round(w["start"] + slice_start, 2), "end": round(w["end"] + slice_start, 2)} for w in s["words"]],
            })

        self.assertEqual(aligned_segments[0]["start"], 1948.0)
        self.assertEqual(aligned_segments[0]["end"], 1953.0)
        self.assertEqual(aligned_segments[1]["start"], 1954.0)
        self.assertEqual(aligned_segments[1]["end"], 1960.0)

        # Evaluator queries candidate window
        extracted = extract_transcript_in_window(aligned_segments, cand_start - 5.0, cand_end + 5.0)
        self.assertEqual(len(extracted["segments"]), 2)
        self.assertIn("What is he trying to craft?", extracted["text"])
        self.assertIn("He found an unraided base", extracted["text"])

    def test_dry_run_weak_moments_strictly_rejected_by_quality_gate(self):
        """Upholding quality gates: real dry-run transcripts (mic setup & rambling) are strictly REJECTED."""
        from llm_curator import score_candidate_locally

        # Candidate 08:36 (mic check / routine greeting)
        cand_mic = {"clip_start": 506.0, "clip_end": 534.0, "type": "AUDIO_ONLY", "audio_spikes": [516.0]}
        segs_mic = [
            {"start": 505.0, "end": 515.0, "text": "Why do I feel like I always have problems every stream? Let's see. My main mic."},
            {"start": 516.0, "end": 530.0, "text": "What's good guys? Hello. Welcome to the stream. What is this?"},
        ]
        scored_mic = score_candidate_locally(cand_mic, segs_mic)
        qgate = QualityGate()
        eval_mic = qgate.evaluate_clip(scored_mic)
        self.assertFalse(eval_mic["is_valid"], "Mic troubleshooting must be strictly rejected")
        self.assertEqual(eval_mic["status"], "REJECT")
        self.assertLess(scored_mic["viral_score"], 50.0)

        # Candidate 26:08 (reaction rambling trailing to handstand)
        cand_ramb = {"clip_start": 1558.0, "clip_end": 1586.0, "type": "AUDIO_ONLY", "audio_spikes": [1568.0]}
        segs_ramb = [
            {"start": 1558.0, "end": 1572.0, "text": "You're not confident enough. You need to press your inventory and offend buttons."},
            {"start": 1573.0, "end": 1586.0, "text": "Why am I bad at it though? Do it. Y'all want me to do that handstand? I don't have a good angle."},
        ]
        scored_ramb = score_candidate_locally(cand_ramb, segs_ramb)
        eval_ramb = qgate.evaluate_clip(scored_ramb)
        self.assertFalse(eval_ramb["is_valid"], "Rambling reaction must be strictly rejected")
        self.assertEqual(eval_ramb["status"], "REJECT")
        self.assertLess(scored_ramb["viral_score"], 75.0)


class TestTranscriptAwareDiscoveryAndTitleIntegrity(unittest.TestCase):
    """Regression tests for transcript-aware ranking, single-signal bounding,
    accurate title generation, and streams without captions.
    """

    def test_transcript_aware_preranking_deprioritizes_routine_setup_and_prioritizes_gameplay_cues(self):
        """Verifies that pre-ranking prioritizes narrative gameplay cues over louder mic setup noise."""
        from candidate_discovery import pre_rank_candidates

        # Candidate 1: 08:36 mic setup (high volume ratio 4.5x, but routine technical issues)
        cand_setup = {
            "clip_start": 506.0,
            "clip_end": 534.0,
            "peak_time": 516.0,
            "type": "AUDIO_ONLY",
            "signals": ["audio_spike"],
            "max_strength": 4.5,
            "strength": 4.5,
            "contrast": 3.0,
            "max_contrast": 3.0,
            "audio_spikes": [516.0],
            "burst_duration": 0.4,
            "is_impulse": False,
        }

        # Candidate 2: Genuine gameplay clutch/investigation (moderate volume 2.6x, but high-stakes Minecraft SMP cues)
        cand_gameplay = {
            "clip_start": 1200.0,
            "clip_end": 1228.0,
            "peak_time": 1210.0,
            "type": "AUDIO_ONLY",
            "signals": ["audio_spike"],
            "max_strength": 2.6,
            "strength": 2.6,
            "contrast": 1.8,
            "max_contrast": 1.8,
            "audio_spikes": [1210.0],
            "burst_duration": 1.2,
            "is_impulse": False,
        }

        # Candidate 3: Rambling inventory banter (low volume ratio 2.5x, 0 cues)
        cand_banter = {
            "clip_start": 1558.0,
            "clip_end": 1586.0,
            "peak_time": 1568.0,
            "type": "AUDIO_ONLY",
            "signals": ["audio_spike"],
            "max_strength": 2.5,
            "strength": 2.5,
            "contrast": 1.5,
            "max_contrast": 1.5,
            "audio_spikes": [1568.0],
            "burst_duration": 0.5,
            "is_impulse": False,
        }

        transcript_segments = [
            {"start": 506.0, "end": 530.0, "text": "Why do I feel like I always have problems every stream? Let's see. My main mic is lagging."},
            {"start": 1200.0, "end": 1225.0, "text": "Wait did he find an unraided base? Look at how many totems and hearts he has, this is insane!"},
            {"start": 1558.0, "end": 1585.0, "text": "You need to press your inventory and offend buttons. Y'all want me to do a handstand? I don't have a good angle."},
        ]

        # Pre-ranking with target_count=2 (forces pre-ranking to select the 2 best out of 3)
        ranked = pre_rank_candidates([cand_setup, cand_gameplay, cand_banter], target_count=2, transcript_segments=transcript_segments)

        self.assertEqual(len(ranked), 2)
        selected_starts = [c["clip_start"] for c in ranked]
        # Candidate 2 (gameplay cue) and Candidate 3 (banter) are kept; Candidate 1 (setup) is eliminated
        self.assertIn(1200.0, selected_starts)
        self.assertNotIn(506.0, selected_starts, "Routine mic setup candidate must be eliminated during pre-ranking")

        # Setup candidate must receive routine setup penalty in pre_score
        from candidate_discovery import calculate_candidate_pre_score
        score_setup = calculate_candidate_pre_score(cand_setup, transcript_segments=transcript_segments)
        score_gameplay = calculate_candidate_pre_score(cand_gameplay, transcript_segments=transcript_segments)
        self.assertLess(score_setup, 20.0, "Setup/mic test should be heavily penalized in pre-ranking")
        self.assertGreater(score_gameplay, 50.0, "Gameplay clutch inquiry should score high in pre-ranking")

    def test_single_signal_audio_candidates_not_assumed_entertaining_and_bounded(self):
        """Verifies single audio spike is bounded and does not outrank corroborated dual-signal candidates."""
        from candidate_discovery import calculate_candidate_pre_score

        # Candidate with single audio spike (no transcript, no heatmap)
        single_cand = {
            "signals": ["audio_spike"],
            "type": "AUDIO_ONLY",
            "max_strength": 5.0,
            "strength": 5.0,
            "contrast": 4.0,
            "max_contrast": 4.0,
            "audio_spikes": [10.0],
            "is_impulse": False,
        }
        score_single = calculate_candidate_pre_score(single_cand)
        # Bounded pre-score
        self.assertLessEqual(score_single, 36.0)

        # Impulse pop (e.g. mic tap / desk hit < 0.15s)
        impulse_cand = {
            "signals": ["audio_spike"],
            "type": "AUDIO_ONLY",
            "max_strength": 5.0,
            "strength": 5.0,
            "contrast": 4.0,
            "max_contrast": 4.0,
            "audio_spikes": [10.0],
            "is_impulse": True,
        }
        score_impulse = calculate_candidate_pre_score(impulse_cand)
        self.assertLess(score_impulse, score_single, "Impulse mic tap must score lower than sustained vocal burst")

        # Multi-signal candidate (audio spike + transcript hook or heatmap peak)
        dual_cand = {
            "signals": ["audio_spike", "transcript_hook"],
            "type": "DUAL_SIGNAL",
            "max_strength": 3.0,
            "strength": 3.0,
            "contrast": 2.0,
            "max_contrast": 2.0,
            "audio_spikes": [10.0],
            "is_impulse": False,
        }
        score_dual = calculate_candidate_pre_score(dual_cand)
        self.assertGreater(score_dual, score_single, "Corroborated dual-signal must outrank single loud spike")

    def test_unsupported_titles_rejected_and_dynamic_titles_grounded_in_transcript(self):
        """Verifies unsupported clickbait is rejected and titles are dynamically grounded in dialogue."""
        from title_generator import verify_title_semantic_accuracy, generate_event_aware_titles

        # Generic safe claim without context must be rejected
        unsupported_title = "He Thought He Was Safe... Then This Happened 💀"
        mic_transcript = "Why do I feel like I always have problems every stream? Let's see. My main mic."
        is_valid_safe, _ = verify_title_semantic_accuracy(unsupported_title, mic_transcript)
        self.assertFalse(is_valid_safe)

        # Mistake claim without context must be rejected
        unsupported_mistake = "This Mistake Cost Him Everything In 10 Seconds 💀"
        is_valid_mistake, _ = verify_title_semantic_accuracy(unsupported_mistake, mic_transcript)
        self.assertFalse(is_valid_mistake)

        # When context actually contains safety/danger, it is accepted
        safe_transcript = "I thought I was completely safe in this bunker, but look who is outside!"
        is_valid_grounded, _ = verify_title_semantic_accuracy(unsupported_title, safe_transcript)
        self.assertTrue(is_valid_grounded)

        # Dynamic title generation for handstand / inventory banter
        handstand_transcript = (
            "You need to press your inventory and offend buttons. "
            "Why am I bad at it though? Do it. Y'all want me to do that handstand? I don't have a good angle."
        )
        best_title, title_candidates, event_data = generate_event_aware_titles(
            transcript_text=handstand_transcript,
            visual_context="",
            used_titles=[],
        )
        self.assertTrue(len(title_candidates) >= 3)
        candidate_titles = [c["title"] if isinstance(c, dict) else str(c) for c in title_candidates]
        # None of the titles should be the generic static phantom title
        self.assertNotIn(unsupported_title, candidate_titles)
        # Titles must reference real elements or dialogue
        combined_titles = " ".join(candidate_titles).lower()
        self.assertTrue(
            "handstand" in combined_titles or "inventory" in combined_titles or "angle" in combined_titles or "stream" in combined_titles or "why" in combined_titles
        )

        # Deduplication using used_titles
        best_title_2, title_candidates_2, _ = generate_event_aware_titles(
            transcript_text=handstand_transcript,
            visual_context="",
            used_titles=[best_title],
        )
        self.assertNotEqual(best_title_2, best_title)

    def test_stream_with_unavailable_captions_falls_back_gracefully(self):
        """Verifies pipeline functions safely without crashing when captions/subtitles are completely unavailable."""
        from candidate_discovery import pre_rank_candidates
        from llm_curator import score_candidate_locally

        cands = [
            {
                "clip_start": 100.0,
                "clip_end": 128.0,
                "peak_time": 114.0,
                "type": "AUDIO_ONLY",
                "signals": ["audio_spike"],
                "max_strength": 3.5,
                "strength": 3.5,
                "contrast": 2.2,
                "max_contrast": 2.2,
                "audio_spikes": [114.0],
                "spike_count": 1,
            },
            {
                "clip_start": 200.0,
                "clip_end": 228.0,
                "peak_time": 214.0,
                "type": "AUDIO_ONLY",
                "signals": ["audio_spike"],
                "max_strength": 2.8,
                "strength": 2.8,
                "contrast": 1.5,
                "max_contrast": 1.5,
                "audio_spikes": [214.0],
                "spike_count": 1,
            },
        ]

        # Case 1: transcript_segments is None
        ranked_none = pre_rank_candidates(cands, target_count=2, transcript_segments=None)
        self.assertEqual(len(ranked_none), 2)
        self.assertGreater(ranked_none[0]["pre_score"], 0)

        # Case 2: transcript_segments is empty list []
        ranked_empty = pre_rank_candidates(cands, target_count=2, transcript_segments=[])
        self.assertEqual(len(ranked_empty), 2)
        self.assertGreater(ranked_empty[0]["pre_score"], 0)

        # Local scoring fallback with empty transcript
        scored = score_candidate_locally(cands[0], transcript_segments=[])
        self.assertIn("viral_score", scored)
        self.assertIn("standalone_score", scored)
        self.assertIn("title_candidates", scored)
        self.assertTrue(len(scored["title_candidates"]) >= 1)

    def test_unsupported_title_claims_strict_health_and_survival(self):
        """Verifies titles cannot claim exact health, survival stakes, or totem pops without evidence."""
        from title_generator import verify_title_semantic_accuracy, generate_event_aware_titles

        # 1. Title claiming One Heart & Survival with only totem/inventory chatter must be rejected
        unsupported_health_title = "One Heart Remaining... Can He Survive This? 😱"
        totem_inventory_transcript = (
            "Look at Kirby or Gobber. They're entering their inventory and pressing their off into total mind instantly without thinking."
        )
        is_valid_health, violations = verify_title_semantic_accuracy(
            title=unsupported_health_title,
            transcript_text=totem_inventory_transcript,
        )
        self.assertFalse(is_valid_health, "One Heart title must be rejected when no health evidence exists")
        self.assertTrue(any("One Heart" in v or "Survive" in v for v in violations))

        # 2. Title claiming Popped Totem without pop evidence must be rejected
        unsupported_pop_title = "He Popped His Totem In The Worst Possible Spot 💀"
        is_valid_pop, violations_pop = verify_title_semantic_accuracy(
            title=unsupported_pop_title,
            transcript_text=totem_inventory_transcript,
        )
        self.assertFalse(is_valid_pop, "Popped Totem title must be rejected when no pop occurred")

        # 3. When clip DOES explicitly contain health and survival dialogue, it is accepted
        real_health_transcript = (
            "Bro I am down to one heart! I have half a heart left! Can I survive this duel?!"
        )
        is_valid_real, _ = verify_title_semantic_accuracy(
            title=unsupported_health_title,
            transcript_text=real_health_transcript,
        )
        self.assertTrue(is_valid_real, "One Heart title must be accepted when clip has genuine health dialogue")

        # 4. generate_event_aware_titles on totem/inventory banter produces grounded titles
        best_title, title_cands, _ = generate_event_aware_titles(
            transcript_text=totem_inventory_transcript,
            visual_context="",
            used_titles=[],
        )
        cand_titles = [c["title"] if isinstance(c, dict) else str(c) for c in title_cands]
        self.assertNotIn(unsupported_health_title, cand_titles)
        self.assertNotIn(unsupported_pop_title, cand_titles)
        combined_titles = " ".join(cand_titles).lower()
        self.assertTrue(
            "inventory" in combined_titles or "hotkeys" in combined_titles or "buttons" in combined_titles or "stream" in combined_titles
        )

    def test_webvtt_and_xml_subtitle_parsing_fallback(self):
        """Verifies WebVTT with varying timestamps and XML subtitle fallbacks parse cleanly."""
        from candidate_discovery import _parse_vtt_subtitles, _parse_xml_subtitles

        # WebVTT with MM:SS.mmm and HH:MM:SS.mmm, cue tags, and unescaping
        vtt_sample = (
            "WEBVTT\n\n"
            "00:01:10.500 --> 00:01:14.200\n"
            "<v Speaker>Hello &amp; welcome to the stream!<c> </c>\n\n"
            "01:14.200 --> 01:17.800\n"
            "What is he trying to craft? &lt;look&gt;\n\n"
            "01:14.200 --> 01:17.800\n"
            "What is he trying to craft? &lt;look&gt;\n"  # Duplicate rolling caption
        )
        vtt_segments = _parse_vtt_subtitles(vtt_sample)
        self.assertEqual(len(vtt_segments), 2, "Rolling duplicate caption must be deduplicated")
        self.assertAlmostEqual(vtt_segments[0]["start"], 70.5)
        self.assertAlmostEqual(vtt_segments[1]["start"], 74.2)
        self.assertIn("trying to craft", vtt_segments[1]["text"])
        self.assertNotIn("<v", vtt_segments[0]["text"])

        # XML srv1 format
        srv1_sample = (
            '<transcript>'
            '<text start="10.5" dur="3.5">Watch out for that creeper!</text>'
            '<text start="14.0" dur="2.0">Did he pop a totem?</text>'
            '</transcript>'
        )
        srv1_segments = _parse_xml_subtitles(srv1_sample)
        self.assertEqual(len(srv1_segments), 2)
        self.assertEqual(srv1_segments[0]["text"], "Watch out for that creeper!")
        self.assertAlmostEqual(srv1_segments[0]["start"], 10.5)

        # XML srv3 format
        srv3_sample = (
            '<timedtext format="3"><body>'
            '<p t="50000" d="4000">He is entering the nether portal</p>'
            '</body></timedtext>'
        )
        srv3_segments = _parse_xml_subtitles(srv3_sample)
        self.assertEqual(len(srv3_segments), 1)
        self.assertAlmostEqual(srv3_segments[0]["start"], 50.0)
        self.assertAlmostEqual(srv3_segments[0]["end"], 54.0)

    def test_bounded_local_transcript_aware_pre_ranking_and_setup_penalty(self):
        """Verifies bounded local probe provides dialogue evidence to penalize stream setup."""
        from candidate_discovery import pre_rank_candidates, calculate_candidate_pre_score

        # Candidate A: Stream setup / mic check (loud 15x audio spike)
        cand_setup = {
            "clip_start": 515.0,
            "clip_end": 545.0,
            "type": "AUDIO_ONLY",
            "signals": ["audio_spike"],
            "max_strength": 15.0,
            "strength": 15.0,
            "contrast": 10.0,
            "max_contrast": 10.0,
            "audio_spikes": [525.0, 530.0],
            "spike_count": 2,
        }

        # Candidate B: Minecraft gameplay inquiry (moderate 6x audio spike)
        cand_gameplay = {
            "clip_start": 1960.0,
            "clip_end": 1990.0,
            "type": "AUDIO_ONLY",
            "signals": ["audio_spike"],
            "max_strength": 6.0,
            "strength": 6.0,
            "contrast": 4.0,
            "max_contrast": 4.0,
            "audio_spikes": [1970.0],
            "spike_count": 1,
        }

        # Candidate C: High-stakes situation (moderate 5x audio spike)
        cand_clutch = {
            "clip_start": 2500.0,
            "clip_end": 2530.0,
            "type": "AUDIO_ONLY",
            "signals": ["audio_spike"],
            "max_strength": 5.0,
            "strength": 5.0,
            "contrast": 3.5,
            "max_contrast": 3.5,
            "audio_spikes": [2510.0],
            "spike_count": 1,
        }

        transcript_segments = [
            {"start": 516.0, "end": 540.0, "text": "let's see my main audio selected my main mic control audio check"},
            {"start": 1961.0, "end": 1985.0, "text": "The marathon is not ending bro what is he trying to craft? What is he trying to craft?"},
            {"start": 2501.0, "end": 2525.0, "text": "Wait what did you do? Look at his totem! No way bro!"},
        ]

        # 1. When pre-ranked with dialogue, cand_setup receives -30 pt penalty
        score_setup = calculate_candidate_pre_score(cand_setup, transcript_segments=transcript_segments)
        score_gameplay = calculate_candidate_pre_score(cand_gameplay, transcript_segments=transcript_segments)
        self.assertLess(score_setup, score_gameplay, "Stream setup must score lower than genuine gameplay inquiry")

        ranked = pre_rank_candidates(
            candidates=[cand_setup, cand_gameplay, cand_clutch],
            target_count=2,
            min_separation_seconds=30.0,
            transcript_segments=transcript_segments,
            verbose=False,
        )
        self.assertEqual(len(ranked), 2)
        selected_starts = [r["clip_start"] for r in ranked]
        self.assertNotIn(515.0, selected_starts, "Stream setup spike must not take an evaluation slot")
        self.assertIn(1960.0, selected_starts)

        # 2. Bounded probe integration when captions are missing
        with patch("candidate_discovery.probe_candidate_transcripts", return_value=transcript_segments) as mock_probe:
            with patch("os.path.exists", return_value=True):
                ranked_probed = pre_rank_candidates(
                    candidates=[cand_setup, cand_gameplay, cand_clutch],
                    target_count=2,
                    audio_path="dummy_audio.m4a",
                    max_probe_candidates=6,
                    verbose=False,
                )
                mock_probe.assert_called_once()
                self.assertEqual(len(ranked_probed), 2)
                self.assertNotIn(515.0, [r["clip_start"] for r in ranked_probed])

    def test_deterministic_candidate_selection_and_cap(self):
        """Verifies deterministic ranking order and strict adherence to target limit <= 3."""
        from candidate_discovery import pre_rank_candidates

        cands = [
            {"clip_start": i * 100.0, "clip_end": i * 100.0 + 25.0, "max_strength": (i % 5) + 1.0, "contrast": 2.0}
            for i in range(1, 11)
        ]

        # Must never exceed target_count
        top_3 = pre_rank_candidates(cands, target_count=3, verbose=False)
        self.assertEqual(len(top_3), 3)

        # Must be strictly deterministic across repeated invocations
        top_3_repeat = pre_rank_candidates(cands, target_count=3, verbose=False)
        self.assertEqual([c["clip_start"] for c in top_3], [c["clip_start"] for c in top_3_repeat])
        self.assertEqual([c["pre_score"] for c in top_3], [c["pre_score"] for c in top_3_repeat])

    def test_visual_evidence_reaction_titles_prevent_fabricated_combat_or_discovery(self):
        """Regression test verifying titles cannot claim combat/fight or first-person discovery during meme reactions."""
        from title_generator import verify_title_semantic_accuracy, generate_event_titles_heuristic

        # Scenario 1: Streamer reads Discord text advice about inventory and totems
        discord_transcript = (
            ">> Yeah, it's so easy. Uh, you're way too long in your inventory. "
            "It slows down your gameplay a lot. Look at Kirby or Gobber. They're entering your inventory "
            "and pressing their off in your totem button instantly without thinking. You're not confident enough in your toteming."
        )
        # Attempting combat title without combat action
        combat_title = "When Totem Hotkeys Decide The Whole Fight ⚡"
        valid, violations = verify_title_semantic_accuracy(
            title=combat_title,
            transcript_text=discord_transcript,
        )
        self.assertFalse(valid, "Title claiming combat/fight must be rejected when only text advice is read")
        self.assertTrue(any("Combat" in v or "Fight" in v for v in violations))

        # Generator must produce reaction/advice-grounded options instead of combat fight titles
        cands = generate_event_titles_heuristic(
            event_data={"category": "GENERAL_GAMEPLAY"},
            transcript_text=discord_transcript + " #stream-memes discord",
        )
        cand_titles = [c["title"] if isinstance(c, dict) else str(c) for c in cands]
        self.assertNotIn("When Totem Hotkeys Decide The Whole Fight ⚡", cand_titles)
        self.assertTrue(any("Truth" in t or "Advice" in t or "Controls" in t for t in cand_titles))

        # Scenario 2: Streamer watching someone else's TikTok video about nether roof
        reaction_transcript = (
            "What is this? A little bit ago, I saw this video of people trying to get rich on the Nether roof. "
            "And in the video, he came across multiple raided bases. And I want to know if it's possible to actually "
            "find an unrated base on the Nether roof. We are watching this video."
        )
        first_person_title = "He Found An Unraided Base On The Nether Roof! 🔥"
        valid_fp, violations_fp = verify_title_semantic_accuracy(
            title=first_person_title,
            transcript_text=reaction_transcript,
        )
        self.assertFalse(valid_fp, "Must reject first-person discovery claim when clip is watching third-party video")
        self.assertTrue(any("Found An Unraided Base" in v for v in violations_fp))

    def test_weak_conversational_opening_hook_scored_below_floor(self):
        """Verifies rambling conversational openings score Hook <= 9.0/20 and fail Scroll-Stop Gate."""
        from viral_detector import calculate_heuristic_viral_score

        # Actual Candidate 1 opening: conversational rambling about TikTok and inventory
        cand1_text = (
            "This is not Pedro Tik Tok, in case y'all didn't know. I saw a bunch of creators commenting. "
            "I'm way too long in my inventory. It slows down my gameplay."
        )
        res1 = calculate_heuristic_viral_score(cand1_text, duration=35.0)
        self.assertLess(res1["breakdown"]["hook_strength"], 12.0, "Conversational opening must not meet 12.0 hook floor")
        self.assertFalse(res1["scroll_stop_worthy"], "Candidate 1 must fail scroll-stop gate")

        # Actual Candidate 2 opening: rambling external video mention
        cand2_text = (
            "videos. I tested forgotten metas on SMPP to see if they're good again. Okay. "
            "That was loud. They clipped your live stream maybe."
        )
        res2 = calculate_heuristic_viral_score(cand2_text, duration=35.0)
        self.assertLess(res2["breakdown"]["hook_strength"], 12.0)
        self.assertFalse(res2["scroll_stop_worthy"])

    def test_zero_approved_clips_when_evidence_insufficient(self):
        """Verifies Quality Gate returns 0 approved clips when real stream candidates lack viral evidence."""
        from llm_curator import evaluate_and_refine_candidates

        # 3 candidate segments mimicking the meme review stream
        segments = [
            {"start": 1558.0, "end": 1595.0, "text": "This is not Pedro TikTok... you're too long in your inventory reading memes."},
            {"start": 1791.0, "end": 1828.0, "text": "videos I tested forgotten metas... what is this claude mod on discord."},
            {"start": 1958.0, "end": 1998.0, "text": "I saw this video of people trying to find a base on nether roof."},
        ]
        cands = [
            {"start": 1558.0, "end": 1595.0, "max_strength": 6.4, "contrast": 3.6, "candidate_id": 1},
            {"start": 1791.0, "end": 1828.0, "max_strength": 11.4, "contrast": 4.3, "candidate_id": 2},
            {"start": 1958.0, "end": 1998.0, "max_strength": 15.6, "contrast": 7.3, "candidate_id": 3},
        ]

        approved = evaluate_and_refine_candidates(
            transcript_segments=segments,
            candidates=cands,
            api_key=None,
            min_score=75.0,
            top_k=3,
        )
        self.assertEqual(len(approved), 0, "All 3 candidates must be rejected; zero approved clips allowed on insufficient evidence")


if __name__ == "__main__":
    unittest.main()
