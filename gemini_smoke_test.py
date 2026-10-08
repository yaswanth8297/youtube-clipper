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
    resolve_gemini_model,
    run_gemini_smoke_test,
)


def main() -> int:
    model_to_test = resolve_gemini_model()
    print("=" * 60)
    print("  GEMINI API PRE-FLIGHT SMOKE TEST")
    print("=" * 60)
    print(f"Target Model: {model_to_test}")

    try:
        res = run_gemini_smoke_test(model_name=model_to_test)
        print("Smoke test PASSED.")
        print(f"Model: {res['model']}")
        print(f"Sample response: {res['response']}")
        print("=" * 60)
        return 0
    except GeminiModelConfigError as e:
        print(f"\n[FATAL] Gemini smoke test FAILED: {e}")
        print("Stopping immediately. Do NOT proceed with pipeline run.")
        print("=" * 60)
        return 1
    except Exception as e:
        print(f"\n[FATAL] Unexpected error during Gemini smoke test: {e}")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
