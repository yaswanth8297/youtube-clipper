"""Pre-Upload Quality Gate & Anti-Cannibalization System for DrDonut Shorts.

Enforces strict quality gate rules:
  - Exact Threshold Gate: score >= 75.0 (Strictly REJECT if < 75.0, no rounding up)
  - Human Scroll-Stop Verification:
      "If I saw this Short while scrolling and knew absolutely nothing about DrDonut,
       would I genuinely want to watch the entire 25 seconds?" (YES / NO)
  - Specific Interest Audit: Rejects generic descriptions like "it is funny"
  - Title Accuracy Gate: Title accuracy score must be >= 8.0/10
  - Anti-Cannibalization: Prevents duplicate/overlapping clips within 60s
"""

import re
from typing import Any, Dict, List, Optional, Tuple

GENERIC_INTEREST_PATTERNS = [
    r"^it is funny\b",
    r"^funny reaction\b",
    r"^because it is funny\b",
    r"^good reaction\b",
    r"^funny moment\b",
    r"^loud scream\b",
    r"^screaming and laughing\b",
    r"^streamer reaction\b",
]


TEST_THRESHOLD = 75.0
PRODUCTION_THRESHOLD = 80.0
MIN_STANDALONE_PRODUCTION = 7.0


class QualityGate:
    def __init__(
        self,
        min_viral_score: float = TEST_THRESHOLD,
        production_threshold: float = PRODUCTION_THRESHOLD,
        min_standalone_score: float = MIN_STANDALONE_PRODUCTION,
        min_time_gap_seconds: float = 60.0,
        min_duration: float = 14.0,
        max_duration: float = 60.0,
        min_title_accuracy: float = 8.0,
    ):
        self.min_viral_score = min_viral_score
        self.production_threshold = production_threshold
        self.min_standalone_score = min_standalone_score
        self.min_time_gap_seconds = min_time_gap_seconds
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.min_title_accuracy = min_title_accuracy

    def evaluate_clip(
        self,
        candidate: Dict[str, Any],
        approved_candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Evaluates candidate against strict quality rules and returns detailed PASS/REJECT report.

        Production Quality Gates:
        1. Hard Standalone Comprehension Floor: standalone_score >= 7.0
           If standalone_score < 7.0, candidate is strictly REJECTED for production.
        2. Two Quality Levels:
           - score < 75.0 -> REJECT
           - 75.0 <= score < 80.0 -> REVIEW_ONLY (provided standalone >= 7.0)
           - score >= 80.0 -> PRODUCTION_CANDIDATE (provided standalone >= 7.0)
        """
        if approved_candidates is None:
            approved_candidates = []

        reasons = []

        # 1. Exact Threshold Gate (No rounding up)
        score = float(candidate.get("viral_score", 0.0))
        if score <= 10.0:
            score = score * 10.0

        if score < self.min_viral_score:
            reasons.append(
                f"Score {score:.1f} is strictly below test threshold {self.min_viral_score:.1f}"
            )

        # 2. Hard Standalone Comprehension Floor (>= 7.0)
        standalone = candidate.get("standalone_score")
        if standalone is None:
            standalone = candidate.get("standalone_understanding")
        if standalone is None and isinstance(candidate.get("breakdown"), dict):
            standalone = candidate["breakdown"].get("standalone_understanding")

        standalone_val = float(standalone) if standalone is not None else 8.0
        if standalone_val < self.min_standalone_score:
            reasons.append(
                f"Standalone comprehension score {standalone_val:.1f}/10 is below required floor "
                f"{self.min_standalone_score:.1f}/10 (comprehension requirement)"
            )

        # 3. Human Scroll-Stop Question Check
        scroll_stop_worthy = candidate.get("scroll_stop_worthy")
        if scroll_stop_worthy is False:
            reasons.append("Failed human scroll-stop question ('Would an outsider watch all 25s?': NO)")

        specific_reason = str(candidate.get("specific_interest_reason", "")).strip()
        if not specific_reason or len(specific_reason.split()) < 5:
            reasons.append("Missing or insufficient specific interest reason")
        else:
            for pat in GENERIC_INTEREST_PATTERNS:
                if re.search(pat, specific_reason.lower()):
                    reasons.append(f"Rejected generic interest reason ('{specific_reason}'). Must describe specific event.")
                    break

        # 4. Title Accuracy Score Check
        title_accuracy = float(candidate.get("title_accuracy_score", 8.0))
        if title_accuracy < self.min_title_accuracy:
            reasons.append(f"Title accuracy {title_accuracy:.1f}/10 is below required {self.min_title_accuracy:.1f}/10")

        # 5. Duration Gate
        start = float(candidate.get("refined_start", candidate.get("clip_start", 0.0)))
        end = float(candidate.get("refined_end", candidate.get("clip_end", start + 25.0)))
        dur = end - start
        if dur < self.min_duration:
            reasons.append(f"Duration {dur:.1f}s is below minimum {self.min_duration:.1f}s")
        elif dur > self.max_duration:
            reasons.append(f"Duration {dur:.1f}s exceeds maximum {self.max_duration:.1f}s")

        # 6. Anti-Cannibalization
        for approved in approved_candidates:
            app_start = float(approved.get("refined_start", approved.get("clip_start", 0.0)))
            gap = abs(start - app_start)
            if gap < self.min_time_gap_seconds:
                reasons.append(
                    f"Clip cannibalization: Timestamp {start:.1f}s is only {gap:.1f}s away from "
                    f"already approved clip at {app_start:.1f}s (required min gap: {self.min_time_gap_seconds:.1f}s)"
                )
                break

        is_passed = (len(reasons) == 0)
        if not is_passed:
            status_text = "REJECT"
            production_status = "REJECT"
        else:
            if score >= self.production_threshold:
                status_text = "PRODUCTION_CANDIDATE"
                production_status = "PRODUCTION_CANDIDATE"
            else:
                status_text = "REVIEW_ONLY"
                production_status = "REVIEW_ONLY"

        summary = (
            f"QUALITY GATE: {status_text} "
            f"(Score: {score:.1f}/100, Standalone: {standalone_val:.1f}/10, "
            f"Thresholds: Test={self.min_viral_score:.1f}, Prod={self.production_threshold:.1f}, MinStandalone={self.min_standalone_score:.1f})"
        )
        if not is_passed:
            summary += f" - Reasons: {'; '.join(reasons)}"

        return {
            "status": status_text,
            "production_status": production_status,
            "is_valid": is_passed,
            "score": score,
            "standalone_score": standalone_val,
            "threshold": self.min_viral_score,
            "production_threshold": self.production_threshold,
            "min_standalone_score": self.min_standalone_score,
            "summary": summary,
            "reasons": reasons,
        }

    def validate_candidate(
        self,
        candidate: Dict[str, Any],
        approved_candidates: List[Dict[str, Any]],
    ) -> Tuple[bool, List[str]]:
        """Legacy helper for pipeline compatibility."""
        res = self.evaluate_clip(candidate, approved_candidates)
        return res["is_valid"], res["reasons"]

    def filter_and_rank_candidates(
        self,
        candidates: List[Dict[str, Any]],
        max_shorts: int = 5,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Ranks candidates by score and applies quality gate."""
        sorted_cands = sorted(
            candidates,
            key=lambda c: (
                float(c.get("viral_score", 0.0)) * 10.0
                if float(c.get("viral_score", 0.0)) <= 10.0
                else float(c.get("viral_score", 0.0))
            ),
            reverse=True,
        )

        approved: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        for cand in sorted_cands:
            res = self.evaluate_clip(cand, approved)
            cand_copy = dict(cand)
            cand_copy["quality_gate_passed"] = res["is_valid"]
            cand_copy["quality_gate_reasons"] = res["reasons"]
            cand_copy["quality_gate_status"] = res["status"]
            cand_copy["production_status"] = res["production_status"]

            if res["is_valid"]:
                if len(approved) < max_shorts:
                    approved.append(cand_copy)
            else:
                rejected.append(cand_copy)

        return approved, rejected

    def validate_gameplay_visuals(
        self,
        video_path: str,
        min_confidence: float = 0.60,
        max_desktop_ratio: float = 0.25,
        sample_count: int = 16,
    ) -> Dict[str, Any]:
        """Validates video slice to ensure Minecraft gameplay content and reject off-game/desktop footage."""
        from visual_optimizer import validate_gameplay_visuals
        return validate_gameplay_visuals(
            video_path=video_path,
            min_gameplay_confidence=min_confidence,
            max_desktop_ratio=max_desktop_ratio,
            sample_count=sample_count,
        )
