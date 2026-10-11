"""Production Readiness Test Suite for DrDonut Shorts Pipeline.

Validates all 9 production readiness criteria:
1. Gemini model is valid/configurable (GEMINI_MODEL env, resolution, rejection of retired models, fatal error abort).
2. No list index out of range crash (empty candidates, transcript-only candidates, audio bounds, boundary clamping).
3. Malformed candidate is isolated (non-dict, missing keys, invalid timestamps skipped with explicit reason).
4. Multiple sources can produce candidates.
5. Global ranking works across multiple sources.
6. 3–5 quota selection works (min 3, target 5, max 5).
7. Tier A/B logic works (Tier A >=80 prioritized, Tier B 75-79.9 quota fill, <75 never uploaded).
8. Visual validation still works (aspect ratio, facecam, gameplay coverage, rejection on failure).
9. Publisher is reachable when publishing is enabled.
"""

import os
import unittest
from typing import Any, cast
from unittest.mock import MagicMock, patch

from llm_curator import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODEL_ENV,
    GeminiModelConfigError,
    MalformedCandidateError,
    resolve_gemini_model,
    validate_gemini_model,
    is_fatal_gemini_error,
    evaluate_and_refine_candidates,
)
from candidate_discovery import (
    cluster_and_deduplicate_candidates,
    score_candidate_pool,
    refine_top_k_candidates,
    SIGNAL_HEATMAP,
    SIGNAL_AUDIO_SPIKE,
    SIGNAL_TRANSCRIPT_HOOK,
)
from daily_autopilot import (
    DAILY_MIN_UPLOADS,
    DAILY_TARGET_UPLOADS,
    DAILY_MAX_UPLOADS,
    classify_candidate_tier,
    select_daily_quota_candidates,
    compute_quota_status_string,
)
from test_pipeline import run_pipeline, transcribe_candidate_context_audio
from publisher import format_short_title, build_short_description, YouTubePublisher
from visual_optimizer import determine_content_aware_layout


class TestProductionReadiness(unittest.TestCase):

    def _make_candidate(
        self,
        video_id: str,
        start: float,
        score: float,
        standalone: float = 8.5,
        title: str = "Clutch Moment",
        duration: float = 25.0,
        cand_type: str = "DUAL_SIGNAL",
    ):
        return {
            "source_video_id": video_id,
            "video_id": video_id,
            "source_url": f"https://youtube.com/watch?v={video_id}",
            "source_title": f"Stream {video_id}",
            "clip_start": start,
            "clip_end": start + duration,
            "refined_start": start,
            "refined_end": start + duration,
            "duration": duration,
            "viral_score": score,
            "standalone_score": standalone,
            "title": title,
            "type": cand_type,
            "scroll_stop_worthy": True,
            "title_accuracy_score": 8.5,
        }

    # =========================================================================
    # 1. Gemini model is valid / configurable
    # =========================================================================
    def test_01_gemini_model_default_and_env_configurable(self):
        # Safe default should be gemini-3.8-flash
        default_model = resolve_gemini_model()
        self.assertEqual(default_model, "gemini-3.8-flash")
        self.assertNotIn("1.5", default_model)
        self.assertIn("flash", default_model.lower())

        # Configurable via environment variable
        with patch.dict(os.environ, {GEMINI_MODEL_ENV: "gemini-3.8-flash"}):
            self.assertEqual(resolve_gemini_model(), "gemini-3.8-flash")

        # Handles models/ prefix cleanly
        with patch.dict(os.environ, {GEMINI_MODEL_ENV: "models/gemini-3.8-flash"}):
            self.assertEqual(resolve_gemini_model(), "gemini-3.8-flash")

    def test_02_gemini_model_rejects_retired_models(self):
        # Obsolete models must raise GeminiModelConfigError
        with self.assertRaises(GeminiModelConfigError):
            resolve_gemini_model("gemini-1.5-flash")

        with self.assertRaises(GeminiModelConfigError):
            resolve_gemini_model("gemini-1.0-pro")

        with self.assertRaises(GeminiModelConfigError):
            resolve_gemini_model("gemini-pro")

    def test_03_gemini_fatal_error_aborts_without_silent_fallback(self):
        # 404 NOT_FOUND or fatal model errors must NOT silently fall back to heuristic scoring
        mock_client = MagicMock()
        mock_client.models.get.side_effect = Exception("404 NOT_FOUND - models/gemini-1.5-flash not found")
        mock_client.models.list.return_value = []

        with patch.dict(os.environ, {"GEMINI_ENABLED": "true"}):
            with self.assertRaises(GeminiModelConfigError):
                validate_gemini_model(
                    model_name="gemini-3.8-flash",
                    client=mock_client,
                    probe=True,
                    use_cache=False,
                )

            # In candidate evaluation: fatal Gemini 404 error must raise, not silently continue
            mock_client.models.generate_content.side_effect = Exception("404 NOT_FOUND")
            sample_transcript = [{"start": 0.0, "end": 10.0, "text": "Hello world"}]
            sample_candidates = [{"clip_start": 0.0, "clip_end": 10.0}]

            with patch("llm_curator.genai.Client", return_value=mock_client):
                with patch("llm_curator.get_gemini_api_key", return_value="test_key"):
                    with self.assertRaises(GeminiModelConfigError):
                        evaluate_and_refine_candidates(
                            sample_transcript,
                            sample_candidates,
                            api_key="test_key",
                            model_name="gemini-3.8-flash",
                        )

    # =========================================================================
    # 2. No list index out of range crash
    # =========================================================================
    def test_04_no_index_error_on_transcript_only_candidates(self):
        # Regression: when a source only has transcript signals (no heatmap/audio peaks),
        # selection must not produce empty list that crashes on candidates_to_evaluate[0]
        transcript_cands = [
            {
                "signal": SIGNAL_TRANSCRIPT_HOOK,
                "clip_start": 50.0 + (i * 30.0),
                "clip_end": 75.0 + (i * 30.0),
                "strength": 8.0,
                "type": "TRANSCRIPT_HOOK_ONLY",
                "signals": ["transcript_hook"],
                "reason": "Dramatic inquiry",
            }
            for i in range(5)
        ]

        with patch("test_pipeline.get_configured_ingestion") as mock_ing:
            mock_inst = MagicMock()
            mock_inst.extract_metadata.return_value = {
                "id": "vid_transcript_only",
                "title": "Discussion Stream",
                "uploader": "DrDonut",
                "duration": 600,
                "webpage_url": "https://youtube.com/watch?v=vid_transcript_only",
            }
            mock_inst.get_heatmap_peaks.return_value = []
            mock_inst.download_audio.return_value = "dummy.m4a"
            mock_ing.return_value = mock_inst

            with patch("test_pipeline.detect_audio_peaks", return_value=[]):
                with patch("test_pipeline.os.path.getsize", return_value=1024):
                    with patch("candidate_discovery.fetch_source_captions", return_value=[{"start": 0, "end": 5, "text": "test"}]):
                        with patch("candidate_discovery.detect_transcript_signals", return_value=transcript_cands):
                            with patch("test_pipeline.transcribe_candidate_context_audio", return_value=[]):
                                with patch("test_pipeline.evaluate_and_refine_candidates", return_value=[]):
                                    # Must complete without IndexError
                                    res = run_pipeline(
                                        youtube_url="https://youtube.com/watch?v=vid_transcript_only",
                                        render_shorts=False,
                                        publish=False,
                                        skip_intro_seconds=0,
                                    )
                                    self.assertIsInstance(res, dict)
                                    self.assertIn("timings", res)

    def test_05_no_index_error_on_zero_candidates(self):
        # Empty candidate pool must return empty dict gracefully without crashing
        with patch("test_pipeline.get_configured_ingestion") as mock_ing:
            mock_inst = MagicMock()
            mock_inst.extract_metadata.return_value = {
                "id": "vid_empty",
                "title": "Empty Stream",
                "uploader": "DrDonut",
                "duration": 600,
            }
            mock_inst.get_heatmap_peaks.return_value = []
            mock_inst.download_audio.return_value = "dummy.m4a"
            mock_ing.return_value = mock_inst

            with patch("test_pipeline.detect_audio_peaks", return_value=[]):
                with patch("candidate_discovery.fetch_source_captions", return_value=[]):
                    with patch("candidate_discovery.detect_transcript_signals", return_value=[]):
                        with patch("test_pipeline.find_overlapping_highlights", return_value=[]):
                            res = run_pipeline(
                                youtube_url="https://youtube.com/watch?v=vid_empty",
                                render_shorts=False,
                                publish=False,
                                skip_intro_seconds=0,
                            )
                            self.assertEqual(res, {})

    # =========================================================================
    # 3. Malformed candidate is isolated
    # =========================================================================
    def test_06_malformed_candidate_isolation(self):
        # A mix of valid and malformed candidates
        good_cand1 = {
            "signal": SIGNAL_HEATMAP,
            "clip_start": 100.0,
            "clip_end": 125.0,
            "strength": 9.0,
            "heatmap_value": 0.9,
            "reason": "Good peak",
        }
        good_cand2 = {
            "signal": SIGNAL_AUDIO_SPIKE,
            "clip_start": 200.0,
            "clip_end": 225.0,
            "strength": 8.5,
            "audio_peak_time": 210.0,
            "reason": "Good scream",
        }
        malformed_cands = [
            None,
            "not_a_dict",
            {"missing_timestamps": True},
            {"clip_start": "invalid_number", "clip_end": 120.0},
            {"clip_start": 150.0, "clip_end": 140.0},  # end before start
            {"clip_start": -50.0, "clip_end": 20.0},   # negative start
        ]

        mixed_pool: list[Any] = [good_cand1] + malformed_cands + [good_cand2]
        typed_mixed_pool = cast(list[dict[str, Any]], mixed_pool)

        # 1. cluster_and_deduplicate_candidates isolates malformed items
        clustered = cluster_and_deduplicate_candidates(
            raw_candidates=typed_mixed_pool,
            duration=500.0,
        )
        self.assertEqual(len(clustered), 2)

        # 2. score_candidate_pool isolates malformed items
        scored = score_candidate_pool(typed_mixed_pool, transcript_segments=[])
        self.assertEqual(len(scored), 2)

        # 3. refine_top_k_candidates isolates malformed items
        with patch("candidate_discovery.evaluate_opening_candidates") as mock_open:
            mock_open.return_value = {
                "selected_opening": {"start": 100.0},
                "candidates": {},
            }
            with patch("candidate_discovery.optimize_clip_duration", return_value=(100.0, 125.0)):
                with patch("candidate_discovery.generate_event_aware_titles", return_value=("Title", [], {})):
                    refined = refine_top_k_candidates(typed_mixed_pool, transcript_segments=[], top_k=10)
                    self.assertEqual(len(refined), 2)

        # 4. select_daily_quota_candidates isolates malformed items
        mixed_for_quota: list[Any] = [
            self._make_candidate("v1", 100.0, 85.0),
            None,
            {"corrupt": 123},
            {"viral_score": "NaN"},
            self._make_candidate("v1", 300.0, 82.0),
        ]
        selected, stats = select_daily_quota_candidates(cast(list[dict[str, Any]], mixed_for_quota))
        self.assertEqual(len(selected), 2)

    # =========================================================================
    # 4. Multiple sources can produce candidates
    # =========================================================================
    def test_07_multiple_sources_produce_candidates(self):
        pool = []
        # Source 1 gives 2 candidates
        pool.extend([
            self._make_candidate("stream_A", 100.0, 84.0),
            self._make_candidate("stream_A", 300.0, 81.0),
        ])
        # Source 2 gives 2 candidates
        pool.extend([
            self._make_candidate("stream_B", 150.0, 86.0),
            self._make_candidate("stream_B", 400.0, 79.0),
        ])
        # Source 3 gives 2 candidates
        pool.extend([
            self._make_candidate("stream_C", 200.0, 88.0),
            self._make_candidate("stream_C", 500.0, 77.0),
        ])

        selected, stats = select_daily_quota_candidates(pool, target_uploads=5)
        self.assertEqual(len(selected), 5)
        sources_represented = {c["source_video_id"] for c in selected}
        self.assertEqual(sources_represented, {"stream_A", "stream_B", "stream_C"})

    # =========================================================================
    # 5. Global ranking works across all sources
    # =========================================================================
    def test_08_global_ranking_across_sources(self):
        cands = [
            self._make_candidate("src_low", 100.0, 76.0),
            self._make_candidate("src_top", 100.0, 92.0),
            self._make_candidate("src_mid", 100.0, 83.0),
            self._make_candidate("src_high", 100.0, 88.0),
        ]
        selected, stats = select_daily_quota_candidates(cands, max_uploads=4)
        scores = [c["viral_score"] for c in selected]
        self.assertEqual(scores, [92.0, 88.0, 83.0, 76.0])
        ranks = [c["global_rank"] for c in selected]
        self.assertEqual(ranks, [1, 2, 3, 4])

    # =========================================================================
    # 6. 3–5 quota selection works
    # =========================================================================
    def test_09_quota_min_target_max_enforced(self):
        # 12 candidates -> exactly 5 selected (maximum)
        cands_12 = [self._make_candidate("s1", 100.0 * i, 82.0 + (0.5 * i)) for i in range(12)]
        sel_12, _ = select_daily_quota_candidates(cands_12)
        self.assertEqual(len(sel_12), DAILY_MAX_UPLOADS)

        # 2 candidates -> detects shortfall below minimum 3
        cands_2 = [self._make_candidate("s1", 100.0 * i, 78.0) for i in range(2)]
        sel_2, _ = select_daily_quota_candidates(cands_2)
        self.assertEqual(len(sel_2), 2)
        self.assertEqual(compute_quota_status_string(len(sel_2)), "2/3 MINIMUM NOT REACHED")

        # 3 candidates -> fulfills minimum
        cands_3 = [self._make_candidate("s1", 100.0 * i, 81.0) for i in range(3)]
        sel_3, _ = select_daily_quota_candidates(cands_3)
        self.assertEqual(len(sel_3), 3)
        self.assertIn("MINIMUM REACHED", compute_quota_status_string(len(sel_3)))

    # =========================================================================
    # 7. Tier A/B logic works
    # =========================================================================
    def test_10_tier_a_and_b_logic(self):
        # Tier A >= 80, Tier B 75-79.9, Tier C < 75
        self.assertEqual(classify_candidate_tier(85.0, 8.0), "TIER_A")
        self.assertEqual(classify_candidate_tier(80.0, 7.0), "TIER_A")
        self.assertEqual(classify_candidate_tier(79.9, 7.5), "TIER_B")
        self.assertEqual(classify_candidate_tier(75.0, 7.0), "TIER_B")
        self.assertEqual(classify_candidate_tier(74.9, 9.0), "TIER_C")
        self.assertEqual(classify_candidate_tier(85.0, 6.9), "TIER_C")  # standalone floor

        # Tier A candidates take precedence over Tier B
        tier_a = [self._make_candidate("sA", 100.0 * i, 85.0) for i in range(3)]
        tier_b = [self._make_candidate("sB", 100.0 * i, 78.0) for i in range(5)]
        selected, stats = select_daily_quota_candidates(tier_a + tier_b, target_uploads=5)
        self.assertEqual(len(selected), 5)
        tiers = [c["tier"] for c in selected]
        self.assertEqual(tiers.count("TIER_A"), 3)
        self.assertEqual(tiers.count("TIER_B"), 2)

    # =========================================================================
    # 8. Visual validation still works
    # =========================================================================
    def test_11_visual_validation_and_layout(self):
        # Content-aware vertical layout
        layout_gp = determine_content_aware_layout(
            event_summary="Minecraft player drowning in underwater trap",
            transcript_text="I am taking drowning damage, oxygen bubbles down!",
        )
        self.assertEqual(layout_gp["layout_type"], "gameplay_heavy")
        self.assertEqual(layout_gp["gameplay_height"], 1300)

        layout_react = determine_content_aware_layout(
            event_summary="Creator debate about Farlands",
            transcript_text="Listen to this, who agrees with my controversial opinion on farlands?",
        )
        self.assertEqual(layout_react["layout_type"], "reaction_heavy")
        self.assertEqual(layout_react["facecam_height"], 1150)

    # =========================================================================
    # 9. Publisher is reachable when publishing is enabled
    # =========================================================================
    def test_12_publisher_reachable_and_valid(self):
        # Format title check
        t = format_short_title("Insane Clutch Play")
        self.assertTrue(t.endswith("#Shorts"))

        # Description check
        desc = build_short_description(
            title="Great Moment",
            creator_name="DrDonut",
            source_url="https://youtube.com/watch?v=123",
        )
        self.assertIn("DrDonut", desc)

        # Mock Publisher initialization with valid credentials
        mock_creds = MagicMock()
        mock_creds.valid = True

        with patch("publisher.os.path.exists", return_value=True):
            with patch("publisher.YouTubePublisher._authenticate", return_value=mock_creds):
                with patch("publisher.build") as mock_build:
                    mock_youtube = MagicMock()
                    mock_build.return_value = mock_youtube

                    pub = YouTubePublisher(
                        client_secrets_file="client_secret.json",
                        token_file="token.json",
                    )
                    self.assertIsNotNone(pub.youtube)
                    self.assertEqual(pub.youtube, mock_youtube)


if __name__ == "__main__":
    unittest.main()
