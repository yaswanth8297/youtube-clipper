"""Safe diagnostic utility for YouTube OAuth credentials.

Validates that client secrets and token configuration files exist, are valid JSON,
contain required OAuth parameters, have matching client IDs, and hold the required
YouTube API scopes.

SECURITY REQUIREMENT:
Never prints secrets, client IDs, refresh tokens, access tokens, or authorization codes.
Only reports boolean PASS/FAIL status.
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple


REQUIRED_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


def resolve_file(primary: str, fallback: str) -> Optional[str]:
    """Resolves which file exists between primary and fallback."""
    if os.path.isfile(primary) and os.path.getsize(primary) > 0:
        return primary
    if os.path.isfile(fallback) and os.path.getsize(fallback) > 0:
        return fallback
    return primary if os.path.exists(primary) else (fallback if os.path.exists(fallback) else None)


def validate_oauth_credentials(
    secrets_file: Optional[str] = None,
    token_file: Optional[str] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """Performs safe, non-leaking diagnostics on OAuth configuration files.

    Returns:
      (all_passed: bool, results: Dict[str, Any])
    """
    resolved_secrets = secrets_file or resolve_file("client_secrets.json", "client_secret.json") or "client_secrets.json"
    resolved_token = token_file or resolve_file("token.json", "token.pickle") or "token.json"

    results: Dict[str, Any] = {
        "secrets_file": os.path.basename(resolved_secrets),
        "token_file": os.path.basename(resolved_token),
        "secrets_file_exists": False,
        "token_file_exists": False,
        "secrets_file_valid_json": False,
        "token_file_valid_json": False,
        "refresh_token_present": False,
        "token_uri_present": False,
        "token_client_id_present": False,
        "secrets_client_id_present": False,
        "client_id_match": False,
        "client_secret_match": False,
        "youtube_upload_scope_present": False,
        "youtube_readonly_scope_present": False,
        "all_required_scopes_present": False,
    }

    # 1. Existence and size
    if os.path.isfile(resolved_secrets) and os.path.getsize(resolved_secrets) > 0:
        results["secrets_file_exists"] = True
    if os.path.isfile(resolved_token) and os.path.getsize(resolved_token) > 0:
        results["token_file_exists"] = True

    if not results["secrets_file_exists"] or not results["token_file_exists"]:
        return False, results

    # 2. JSON Validation
    secrets_data: Dict[str, Any] = {}
    try:
        with open(resolved_secrets, "r", encoding="utf-8") as f:
            secrets_data = json.load(f)
        if isinstance(secrets_data, dict):
            results["secrets_file_valid_json"] = True
    except Exception:
        results["secrets_file_valid_json"] = False

    token_data: Dict[str, Any] = {}
    try:
        with open(resolved_token, "r", encoding="utf-8") as f:
            token_data = json.load(f)
        if isinstance(token_data, dict):
            results["token_file_valid_json"] = True
    except Exception:
        results["token_file_valid_json"] = False

    if not results["secrets_file_valid_json"] or not results["token_file_valid_json"]:
        return False, results

    # 3. refresh_token validation (must be non-empty string)
    rt = token_data.get("refresh_token")
    if isinstance(rt, str) and len(rt.strip()) > 0:
        results["refresh_token_present"] = True

    # 4. token_uri validation
    turi = token_data.get("token_uri")
    if isinstance(turi, str) and len(turi.strip()) > 0:
        results["token_uri_present"] = True

    # 5. Client ID Comparison
    token_cid = token_data.get("client_id")
    client_info = secrets_data.get("installed") or secrets_data.get("web") or {}
    secrets_cid = client_info.get("client_id") or secrets_data.get("client_id")

    if isinstance(token_cid, str) and len(token_cid.strip()) > 0:
        results["token_client_id_present"] = True
    if isinstance(secrets_cid, str) and len(secrets_cid.strip()) > 0:
        results["secrets_client_id_present"] = True

    if results["token_client_id_present"] and results["secrets_client_id_present"]:
        results["client_id_match"] = (token_cid.strip() == secrets_cid.strip())

    # Client Secret Comparison (if present in both)
    token_csec = token_data.get("client_secret")
    secrets_csec = client_info.get("client_secret") or secrets_data.get("client_secret")
    if isinstance(token_csec, str) and isinstance(secrets_csec, str):
        results["client_secret_match"] = (token_csec.strip() == secrets_csec.strip())
    elif not token_csec:
        # If token.json does not carry client_secret, consider it neutral (N/A)
        results["client_secret_match"] = True

    # 6. Scopes validation
    raw_scopes = token_data.get("scopes", [])
    if isinstance(raw_scopes, str):
        token_scopes = raw_scopes.split()
    elif isinstance(raw_scopes, list):
        token_scopes = [str(s) for s in raw_scopes]
    else:
        token_scopes = []

    has_upload = "https://www.googleapis.com/auth/youtube.upload" in token_scopes
    has_readonly = "https://www.googleapis.com/auth/youtube.readonly" in token_scopes
    results["youtube_upload_scope_present"] = has_upload
    results["youtube_readonly_scope_present"] = has_readonly
    results["all_required_scopes_present"] = has_upload and has_readonly

    all_passed = (
        results["secrets_file_exists"]
        and results["token_file_exists"]
        and results["secrets_file_valid_json"]
        and results["token_file_valid_json"]
        and results["refresh_token_present"]
        and results["token_uri_present"]
        and results["token_client_id_present"]
        and results["secrets_client_id_present"]
        and results["client_id_match"]
        and results["all_required_scopes_present"]
    )
    return all_passed, results


def print_diagnostic_report(all_passed: bool, r: Dict[str, Any]) -> None:
    """Safely prints diagnostic report without ever logging secrets."""
    print("=" * 70)
    print("  YOUTUBE OAUTH CREDENTIALS SAFE DIAGNOSTIC REPORT")
    print("=" * 70)
    print(f"  * Client secrets file found  : {'PASS' if r['secrets_file_exists'] else 'FAIL'} ({r['secrets_file']})")
    print(f"  * Token file found           : {'PASS' if r['token_file_exists'] else 'FAIL'} ({r['token_file']})")
    print(f"  * Client secrets valid JSON  : {'PASS' if r['secrets_file_valid_json'] else 'FAIL'}")
    print(f"  * Token file valid JSON      : {'PASS' if r['token_file_valid_json'] else 'FAIL'}")
    print(f"  * refresh_token present      : {'PASS' if r['refresh_token_present'] else 'FAIL'}")
    print(f"  * token_uri present          : {'PASS' if r['token_uri_present'] else 'FAIL'}")
    print(f"  * token.json client_id       : {'PASS' if r['token_client_id_present'] else 'FAIL'}")
    print(f"  * client_secrets.json client_id: {'PASS' if r['secrets_client_id_present'] else 'FAIL'}")
    print(f"  * client_id match            : {'PASS' if r['client_id_match'] else 'FAIL'}")
    print(f"  * client_secret match        : {'PASS' if r['client_secret_match'] else 'FAIL'}")
    print(f"  * YouTube upload scope       : {'PASS' if r['youtube_upload_scope_present'] else 'FAIL'}")
    print(f"  * YouTube readonly scope     : {'PASS' if r['youtube_readonly_scope_present'] else 'FAIL'}")
    print("=" * 70)
    if all_passed:
        print("  SAFE DIAGNOSTIC STATUS       : ALL CHECKS PASSED")
    else:
        print("  SAFE DIAGNOSTIC STATUS       : FAILED")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    passed, diag_results = validate_oauth_credentials()
    print_diagnostic_report(passed, diag_results)
    sys.exit(0 if passed else 1)

