"""Step 1 Preflight: Probe live Antigravity model IDs via ConversationService."""

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

PROMPT = "Reply with ONLY the word OK. Do not call any tools."

MODEL_CANDIDATES = [
    ("hydrogen", ["gemini-4-hydrogen-high"]),
    ("flash_3_8", ["gemini-3.8-flash", "gemini-3.8-flash-high", "gemini-3.8-flash-tiered"]),
    ("flash_3_6", ["gemini-3.6-flash", "gemini-3.6-flash-high"]),
    ("pro_3_1", ["gemini-3.1-pro-preview", "gemini-3.1-pro-high", "gemini-3.1-pro"]),
]


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call_service(method: str, payload: dict) -> tuple[int, dict | str]:
    addr = os.environ["ANTIGRAVITY_LS_ADDRESS"]
    csrf = os.environ["ANTIGRAVITY_CSRF_TOKEN"]
    url = f"http://{addr}/product.v1.ConversationService/{method}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf,
        },
        method="POST",
    )
    opener = _opener()
    try:
        with opener.open(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = body
        return exc.code, parsed
    except Exception as exc:
        return 0, str(exc)


def inspect_transcript(cid: str) -> dict:
    p = Path.home() / f".gemini/antigravity/brain/{cid}/.system_generated/logs/transcript.jsonl"
    if not p.exists():
        return {"exists": False, "models": [], "errors": [], "assistant_replies": [], "lines": 0}
    models: list[str] = []
    errors: list[str] = []
    replies: list[str] = []
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines:
        try:
            obj = json.loads(line)
        except Exception:
            continue
        m = obj.get("model")
        if m and m not in models:
            models.append(m)
        if obj.get("type") in ("ERROR", "error") or obj.get("error"):
            errors.append(json.dumps(obj.get("error") or obj, ensure_ascii=False)[:400])
        status = str(obj.get("status", ""))
        if status == "ERROR":
            errors.append(json.dumps(obj, ensure_ascii=False)[:400])
        if obj.get("type") in ("ASSISTANT", "MODEL_RESPONSE", "RESPONSE") or obj.get("role") == "model":
            c = obj.get("content") or obj.get("text") or ""
            if c:
                replies.append(str(c)[:200])
        elif "content" in obj and obj.get("type") not in ("USER_INPUT", "user_input") and obj.get("model"):
            replies.append(str(obj["content"])[:200])
    return {
        "exists": True,
        "lines": len(lines),
        "models": models,
        "errors": errors,
        "assistant_replies": replies,
    }


def cmd_launch(out_path: Path, candidates_mode: str = "primary") -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"probes": {}}
    probes = existing.get("probes", {})

    for family, cand_list in MODEL_CANDIDATES:
        if candidates_mode == "primary":
            to_try = cand_list
        else:
            # Try fallbacks not yet attempted for families that failed or were rejected
            prev = probes.get(family, {})
            tried = {a["requested_model"] for a in prev.get("attempts", [])}
            to_try = [c for c in cand_list if c not in tried]
            if not to_try or prev.get("verified_available"):
                continue

        attempts = probes.get(family, {}).get("attempts", [])
        for model_id in to_try:
            payload = {
                "title": f"Exp7 Preflight {model_id}",
                "model": model_id,
                "tags": ["audio-bench-exp7-preflight", family],
                "projectId": "outside-of-project",
                "prompt": [{"text": PROMPT}],
            }
            status, body = call_service("CreateConversation", payload)
            cid = body.get("conversation", {}).get("id") if isinstance(body, dict) else None
            attempt = {
                "requested_model": model_id,
                "create_http_status": status,
                "conversation_id": cid,
                "create_error": None if cid else body,
            }
            attempts.append(attempt)
            if cid:
                # Got a conversation created; stop trying fallbacks until collected
                break
        probes[family] = {"attempts": attempts, "verified_available": False}

    existing["probes"] = probes
    out_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(existing, indent=2, ensure_ascii=False))


def matches_family(family: str, actual_model: str) -> bool:
    if family == "hydrogen":
        return actual_model.startswith("gemini-4-hydrogen")
    if family == "flash_3_8":
        return "3.8" in actual_model or "3-8" in actual_model
    if family == "flash_3_6":
        return "3.6" in actual_model or "3-6" in actual_model
    if family == "pro_3_1":
        return "3.1" in actual_model or "3-1" in actual_model
    return False


def cmd_collect(out_path: Path) -> None:
    data = json.loads(out_path.read_text(encoding="utf-8"))
    probes = data.get("probes", {})
    pending_cids: list[str] = []

    for family, entry in probes.items():
        verified = False
        for att in entry.get("attempts", []):
            cid = att.get("conversation_id")
            if not cid:
                continue
            g_status, g_body = call_service("GetConversation", {"conversationId": cid})
            att["get_http_status"] = g_status
            if isinstance(g_body, dict):
                state = g_body.get("state", {})
                att["runState"] = state.get("runState")
                att["summary"] = state.get("summary")
                if state.get("runState") not in ("RUN_STATE_IDLE", "RUN_STATE_CANCELLING", None):
                    pending_cids.append(cid)
            tr = inspect_transcript(cid)
            att["transcript"] = tr
            actual_models = tr.get("models", [])
            att["actual_models"] = actual_models
            att["exact_match"] = att["requested_model"] in actual_models
            att["family_match"] = any(matches_family(family, m) for m in actual_models)
            if (
                att.get("runState") == "RUN_STATE_IDLE"
                and att["family_match"]
                and not tr.get("errors")
                and tr.get("assistant_replies")
            ):
                verified = True
            # Archive once idle (or errored)
            if att.get("runState") == "RUN_STATE_IDLE" and not att.get("archived"):
                u_status, _ = call_service(
                    "UpdateConversation",
                    {"conversationId": cid, "annotations": {"archived": True}},
                )
                att["archived"] = (u_status == 200)
        entry["verified_available"] = verified

    data["pending_conversation_ids"] = pending_cids
    data["all_four_verified"] = all(
        probes.get(fam, {}).get("verified_available", False)
        for fam, _ in MODEL_CANDIDATES
    )
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(data, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 7 Model Preflight Probe")
    parser.add_argument("action", choices=["launch", "launch-fallbacks", "collect"])
    parser.add_argument("--out", default="./outputs_v2/outputs/exp7/preflight.json")
    args = parser.parse_args()
    out_p = Path(args.out)
    if args.action == "launch":
        cmd_launch(out_p, "primary")
    elif args.action == "launch-fallbacks":
        cmd_launch(out_p, "fallbacks")
    else:
        cmd_collect(out_p)


if __name__ == "__main__":
    main()
