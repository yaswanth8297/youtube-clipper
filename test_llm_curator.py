import unittest
from unittest.mock import MagicMock, patch
from llm_curator import (
    extract_transcript_in_window,
    evaluate_and_refine_candidates,
)


class TestLLMCurator(unittest.TestCase):

    def setUp(self):
        self.sample_transcript = [
            {
                "start": 10.0,
                "end": 14.0,
                "text": "Hey guys welcome back to the stream!",
                "words": [
                    {"word": "Hey", "start": 10.0, "end": 10.5},
                    {"word": "guys", "start": 10.5, "end": 11.0},
                    {"word": "welcome", "start": 11.0, "end": 12.0},
                ],
            },
            {
                "start": 15.0,
                "end": 22.0,
                "text": "Wait what happened to the farlands and world border?!",
                "words": [
                    {"word": "Wait", "start": 15.0, "end": 15.5},
                    {"word": "what", "start": 15.5, "end": 16.0},
                    {"word": "happened", "start": 16.0, "end": 16.5},
                ],
            },
            {
                "start": 23.0,
                "end": 35.0,
                "text": "It is literally 12 million blocks away who agrees with this!",
                "words": [],
            },
        ]

        self.sample_candidates = [
            {
                "clip_start": 15.0,
                "clip_end": 30.0,
                "audio_spikes": [18.5],
                "heatmap_value": 0.85,
            }
        ]

    def test_extract_transcript_in_window(self):
        data = extract_transcript_in_window(self.sample_transcript, 12.0, 25.0)
        self.assertIn("welcome back", data["text"])
        self.assertIn("farlands", data["text"])
        self.assertIn("12 million", data["text"])
        self.assertEqual(len(data["segments"]), 3)

    def test_curator_without_api_key(self):
        # When no API key is set, curator should gracefully warn and return candidates
        results = evaluate_and_refine_candidates(
            self.sample_transcript,
            self.sample_candidates,
            api_key=None,
            min_score=60.0,
        )
        self.assertEqual(len(results), 1)
        # Should skip leading filler word "Wait" at 15.0s and snap to "what" at 15.5s
        self.assertEqual(results[0]["clip_start"], 15.5)
        # Optimal duration constraint check: 25 to 45 seconds
        duration = results[0]["clip_end"] - results[0]["clip_start"]
        self.assertTrue(25.0 <= duration <= 45.0)

        # Ensure fallback title is NOT a static repeated duplicate
        metadata = results[0].get("metadata", {})
        title = metadata.get("title", "")
        self.assertNotEqual(title.strip().lower(), "drdonut insane play")
        self.assertTrue(len(title) > 0)

    def test_metadata_structure_and_uniqueness(self):
        results = evaluate_and_refine_candidates(
            self.sample_transcript,
            self.sample_candidates,
            api_key=None,
            min_score=60.0,
        )
        res = results[0]
        self.assertIn("metadata", res)
        meta = res["metadata"]

        # Check title formatting constraints
        self.assertIn("title", meta)
        self.assertLessEqual(len(meta["title"]), 60)
        self.assertNotEqual(meta["title"], "drdonut insane play")

        # Check description and tags
        self.assertIn("description", meta)
        self.assertIn("tags", meta)
        self.assertIsInstance(meta["tags"], list)
        self.assertIn("DrDonut", meta["tags"])
        self.assertIn("hashtags", meta)
        self.assertIn("#Shorts", meta["hashtags"])

    def test_snap_to_hook_onset_eliminates_dead_preroll(self):
        from llm_curator import snap_to_hook_onset

        # Candidate starts at 13.0s (silent pause before speech at 15.0s)
        snapped = snap_to_hook_onset(13.0, self.sample_transcript)
        # Should skip leading filler word "Wait" (15.0s) and snap to high-value hook onset "what" at 15.5s
        self.assertEqual(snapped, 15.5)

    def test_refine_clip_boundaries(self):
        from llm_curator import refine_clip_boundaries

        # Short clip (15s to 25s = 10s) -> should skip filler "Wait", add cooldown and enforce minimum 25s when requested
        start, end = refine_clip_boundaries(
            15.0, 25.0, self.sample_transcript, cooldown_buffer=1.8, min_duration=25.0
        )
        self.assertEqual(start, 15.5)
        self.assertAlmostEqual(end - start, 25.0, places=1)

        # Long clip (15s to 70s = 55s) -> should clamp to maximum 45s when requested
        start_long, end_long = refine_clip_boundaries(
            15.0, 70.0, self.sample_transcript, max_duration=45.0
        )
        self.assertEqual(start_long, 15.5)
        self.assertAlmostEqual(end_long - start_long, 45.0, places=1)

    def test_snap_to_hook_onset_all_filler_words(self):
        from llm_curator import snap_to_hook_onset

        transcript_with_fillers = [
            {
                "start": 50.0,
                "end": 60.0,
                "text": "Yeah um uh like okay alright so wait haha hahaha don't touch that!",
                "words": [
                    {"word": "Yeah", "start": 50.0, "end": 50.4},
                    {"word": "um", "start": 50.5, "end": 50.8},
                    {"word": "uh", "start": 50.9, "end": 51.2},
                    {"word": "like", "start": 51.3, "end": 51.6},
                    {"word": "okay", "start": 51.7, "end": 52.0},
                    {"word": "alright", "start": 52.1, "end": 52.5},
                    {"word": "so", "start": 52.6, "end": 52.8},
                    {"word": "wait", "start": 52.9, "end": 53.2},
                    {"word": "haha", "start": 53.3, "end": 53.6},
                    {"word": "hahaha", "start": 53.7, "end": 54.2},
                    # 0.8s silence gap (> 0.5s)
                    {"word": "don't", "start": 55.0, "end": 55.4},
                    {"word": "touch", "start": 55.5, "end": 55.8},
                    {"word": "that", "start": 55.9, "end": 56.2},
                ],
            }
        ]

        # Starting candidate at 50.0s (where the filler chatter begins)
        snapped = snap_to_hook_onset(50.0, transcript_with_fillers)
        # Should skip ALL leading filler words and snap strictly to "don't" at 55.0s
        self.assertEqual(snapped, 55.0)

    def test_run_gemini_smoke_test_success(self):
        from llm_curator import run_gemini_smoke_test
        from unittest.mock import MagicMock, patch

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "OK"
        mock_client.models.generate_content.return_value = mock_response

        with patch("llm_curator.get_gemini_api_key", return_value="valid_api_key"):
            with patch("llm_curator.genai.Client", return_value=mock_client):
                with patch("llm_curator.validate_gemini_model"):
                    result = run_gemini_smoke_test(model_name="gemini-3.8-flash")
                    self.assertTrue(result["success"])
                    self.assertEqual(result["model"], "gemini-3.8-flash")
                    self.assertEqual(result["response"], "OK")

    def test_run_gemini_smoke_test_404_or_fatal_failure_raises(self):
        from llm_curator import run_gemini_smoke_test, GeminiModelConfigError
        from unittest.mock import MagicMock, patch

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = Exception("404 NOT_FOUND")

        with patch("llm_curator.get_gemini_api_key", return_value="valid_api_key"):
            with patch("llm_curator.genai.Client", return_value=mock_client):
                with patch("llm_curator.validate_gemini_model"):
                    with self.assertRaises(GeminiModelConfigError):
                        run_gemini_smoke_test(model_name="gemini-3.8-flash")

    def test_run_gemini_smoke_test_no_key_raises(self):
        from llm_curator import run_gemini_smoke_test, GeminiModelConfigError
        from unittest.mock import patch

        with patch("llm_curator.get_gemini_api_key", return_value=None):
            with self.assertRaises(GeminiModelConfigError):
                run_gemini_smoke_test(model_name="gemini-3.8-flash")


    @patch("time.sleep")
    def test_429_retry_with_exponential_backoff(self, mock_sleep):
        from llm_curator import GeminiRateLimiter

        limiter = GeminiRateLimiter(rpm_limit=100.0, jitter=False)
        mock_api = MagicMock()
        mock_api.side_effect = [
            Exception("429 RESOURCE_EXHAUSTED: Quota exceeded"),
            Exception("429 RESOURCE_EXHAUSTED: Rate limit hit"),
            "SUCCESS_RESPONSE",
        ]

        result = limiter.execute_with_retry(mock_api)
        self.assertEqual(result, "SUCCESS_RESPONSE")
        self.assertEqual(limiter.gemini_retry_count, 2)
        self.assertEqual(limiter.gemini_429_count, 2)
        self.assertEqual(limiter.gemini_success_count, 1)
        self.assertEqual(limiter.gemini_failed_count, 0)
        mock_sleep.assert_any_call(8.0)
        mock_sleep.assert_any_call(16.0)

    @patch("time.sleep")
    def test_retry_after_handling(self, mock_sleep):
        from llm_curator import GeminiRateLimiter, extract_retry_after

        err1 = Exception("Resource exhausted. Please retry in 12.5s.")
        self.assertEqual(extract_retry_after(err1), 12.5)

        err2 = Exception("Rate limit")
        err2.details = [{"retryDelay": "3.5s"}]
        self.assertEqual(extract_retry_after(err2), 3.5)

        err3 = Exception("Rate limit")
        mock_resp = MagicMock()
        mock_resp.headers = {"Retry-After": "7.0"}
        err3.response = mock_resp
        self.assertEqual(extract_retry_after(err3), 7.0)

        limiter = GeminiRateLimiter(rpm_limit=100.0, jitter=False)
        mock_api = MagicMock()
        mock_api.side_effect = [
            Exception("Resource exhausted. Please retry in 4.0s."),
            "OK",
        ]
        result = limiter.execute_with_retry(mock_api)
        self.assertEqual(result, "OK")
        mock_sleep.assert_any_call(4.0)

    def test_rpm_delay_pacing(self):
        import os
        import time
        from llm_curator import compute_rpm_delay, GeminiRateLimiter

        self.assertEqual(compute_rpm_delay(4.0, jitter=False), 15.0)
        self.assertEqual(compute_rpm_delay(6.0, jitter=False), 10.0)

        with patch.dict(os.environ, {"GEMINI_RPM_LIMIT": "12"}):
            self.assertEqual(compute_rpm_delay(jitter=False), 5.0)

        limiter = GeminiRateLimiter(rpm_limit=60.0, jitter=False)
        limiter.last_request_time = time.time() - 0.4
        with patch("time.sleep") as mock_sleep:
            waited = limiter.wait_for_slot()
            self.assertAlmostEqual(waited, 0.6, places=1)
            mock_sleep.assert_called_once()

    @patch("time.sleep")
    def test_permanent_gemini_failure_exhausts_retries(self, mock_sleep):
        from llm_curator import GeminiRateLimiter

        limiter = GeminiRateLimiter(rpm_limit=100.0, max_retries=3, jitter=False)
        mock_api = MagicMock()
        mock_api.side_effect = Exception("429 RESOURCE_EXHAUSTED")

        result = limiter.execute_with_retry(mock_api, candidate_count=4)
        self.assertIsNone(result)
        self.assertEqual(limiter.gemini_retry_count, 3)
        self.assertEqual(limiter.gemini_429_count, 4)
        self.assertEqual(limiter.gemini_failed_count, 4)
        self.assertEqual(limiter.gemini_success_count, 0)

    @patch("time.sleep")
    @patch("llm_curator.validate_gemini_model")
    def test_no_heuristic_score_after_429_exhaustion(self, mock_validate, mock_sleep):
        from llm_curator import evaluate_and_refine_candidates

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = Exception("429 RESOURCE_EXHAUSTED: quota exceeded")

        candidates = [
            {"clip_start": 10.0, "clip_end": 35.0, "audio_spikes": [15.0], "heatmap_value": 0.8},
            {"clip_start": 50.0, "clip_end": 75.0, "audio_spikes": [55.0], "heatmap_value": 0.9},
        ]

        with patch("llm_curator.get_gemini_api_key", return_value="fake_key"):
            with patch("llm_curator.genai.Client", return_value=mock_client):
                results = evaluate_and_refine_candidates(
                    self.sample_transcript,
                    candidates,
                    api_key="fake_key",
                    min_score=75.0,
                )
                self.assertEqual(results, [])

    @patch("time.sleep")
    @patch("llm_curator.validate_gemini_model")
    def test_successful_scoring_after_retry(self, mock_validate, mock_sleep):
        import json
        from llm_curator import evaluate_and_refine_candidates

        mock_client = MagicMock()
        mock_valid_response = MagicMock()
        gemini_json = [
            {
                "candidate_id": 1,
                "viral_score": 88.5,
                "standalone_score": 9.0,
                "refined_start": 15.5,
                "refined_end": 32.0,
                "best_title": "He Thought This Would Actually Work 💀",
                "title_candidates": ["He Thought This Would Actually Work 💀"],
                "description": "Crazy moment",
                "tags": ["DrDonut", "Shorts"],
                "hashtags": "#DrDonut #Shorts",
                "reason": "High drama and payoff",
            }
        ]
        mock_valid_response.text = json.dumps(gemini_json)

        mock_client.models.generate_content.side_effect = [
            Exception("429 RESOURCE_EXHAUSTED"),
            mock_valid_response,
        ]

        candidates = [
            {"clip_start": 15.0, "clip_end": 30.0, "audio_spikes": [18.5], "heatmap_value": 0.85}
        ]

        with patch("llm_curator.get_gemini_api_key", return_value="fake_key"):
            with patch("llm_curator.genai.Client", return_value=mock_client):
                results = evaluate_and_refine_candidates(
                    self.sample_transcript,
                    candidates,
                    api_key="fake_key",
                    min_score=75.0,
                )
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0]["viral_score"], 88.5)
                self.assertEqual(results[0]["standalone_score"], 9.0)
                self.assertEqual(results[0]["title"], "He Thought This Would Actually Work 💀")


if __name__ == "__main__":
    unittest.main()