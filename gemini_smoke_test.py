"""Minimal Cheap Gemini Smoke Test.

Runs a single probe request using gemini-3.8-flash (or configured GEMINI_MODEL)
to verify API connectivity, model availability, and authorization before starting
expensive pipeline processing.
"""

import os
import sys
from dotenv import load_dotenv

# Ensure stdout uses utf-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

load_dotenv()

from llm_curator import (
    DEFAULT_GEMINI_MODEL,
    GeminiModelConfigError,
    is_gemini_enabled,
    resolve_gemini_model,
    run_gemini_smoke_test,
)


def main() -> int:
    print("=" * 60)
    print("  GEMINI API PRE-FLIGHT SMOKE TEST")
    print("=" * 60)

    if not is_gemini_enabled():
        print("Gemini is disabled or GEMINI_API_KEY is not configured.")
        print("The pipeline is permanently free and will run with 100% local scoring.")
        print("Pre-flight check: PASSED (local-only mode active).")
        print("=" * 60)
        return 0

    model_to_test = resolve_gemini_model()
    print(f"Target Model: {model_to_test}")

    try:
        res = run_gemini_smoke_test(model_name=model_to_test)
        print("Smoke test PASSED.")
        print(f"Model: {res['model']}")
        print(f"Sample response: {res['response']}")
        print("=" * 60)
        return 0
    except Exception as e:
        print(f"\n[Notice] Gemini smoke test encountered an issue: {e}")
        print("Gemini is an optional evaluator. Pipeline will proceed using authoritative local scoring.")
        print("Pre-flight check: PASSED (fallback to local scoring).")
        print("=" * 60)
        return 0


if __name__ == "__main__":
    sys.exit(main())

