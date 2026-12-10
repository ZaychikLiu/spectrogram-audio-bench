"""Exp 7: Fair Multi-Model Audio & Spectrogram Arena Harness & Evaluator."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

TASK_TO_EXP6 = [
    ("Exp2_SVG", "6A_svg", "svg", None),
    ("Exp2_CodeSynth", "6B_synth_code", "python", None),
    ("T1_Blind_DSP", "6C_t1_blind", "python", None),
    ("T1_Vision_DSP", "6C_t1_vision", "python", "./data_v1/outputs/route1/t1_in.png"),
    ("T1_NativeAudio_DSP", "6D_t1_native_audio", "python", "./data_v1/dataset/clip1_en_noisy.wav"),
    ("T2_Vision_DSP", "6E_t2_vision", "python", "./data_v1/outputs/route1/t2_in.png"),
    ("T2_NativeAudio_DSP", "6E_t2_native_audio", "python", "./data_v1/dataset/clip2_zh_clean.wav"),
    ("T3a_Vision_DSP", "6F_t3a_vision", "python", "./data_v1/outputs/route1/t3a_in.png"),
    ("T3a_NativeAudio_DSP", "6F_t3a_native_audio", "python", "./data_v1/dataset/clip1_en_clean.wav"),
    ("T3b_Vision_DSP", "6C_t3b_vision", "python", "./data_v1/outputs/route1/t3b_in.png"),
    ("T3b_NativeAudio_DSP", "6G_t3b_native_audio", "python", "./data_v1/dataset/clip3_en_gapped.wav"),
]

RSVG_BIN = "/opt/homebrew/bin/rsvg-convert"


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
        with opener.open(req, timeout=25) as resp:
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


def read_transcript_events(cid: str) -> list[dict]:
    base = Path.home() / f".gemini/antigravity/brain/{cid}/.system_generated/logs"
    full_p = base / "transcript_full.jsonl"
    compact_p = base / "transcript.jsonl"
    target = full_p if full_p.exists() else compact_p
    if not target.exists():
        return []
    events: list[dict] = []
    for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except Exception:
            continue
    return events


def parse_iso_ts(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def audit_transcript(cid: str, requested_model: str, expected_target: str | None) -> dict:
    events = read_transcript_events(cid)
    models: list[str] = []
    tool_calls: list[dict] = []
    errors: list[str] = []
    assistant_chunks: list[str] = []
    timestamps: list[float] = []

    for ev in events:
        t = parse_iso_ts(ev.get("created_at"))
        if t is not None:
            timestamps.append(t)
        m = ev.get("model")
        if m and m not in models:
            models.append(m)
        if ev.get("type") == "ERROR_MESSAGE" or ev.get("error"):
            errors.append(str(ev.get("error") or ev.get("content") or ev)[:400])
        for tc in ev.get("tool_calls") or []:
            tool_calls.append({"name": tc.get("name"), "args": tc.get("args")})
        if ev.get("type") == "PLANNER_RESPONSE":
            c = ev.get("content")
            if isinstance(c, str) and c.strip():
                assistant_chunks.append(c)

    if expected_target is None:
        isolation_passed = len(tool_calls) == 0
    else:
        isolation_passed = len(tool_calls) >= 1 and all(
            tc["name"] == "read_file" and (tc["args"] or {}).get("Path") == expected_target
            for tc in tool_calls
        )

    latency_s = round(max(timestamps) - min(timestamps), 2) if len(timestamps) >= 2 else None
    return {
        "conversation_id": cid,
        "requested_model": requested_model,
        "verified_model_ids": models,
        "exact_model_match": (models == [requested_model]) or (requested_model in models and len(models) == 1),
        "tool_calls_used": tool_calls,
        "expected_target": expected_target,
        "isolation_passed": isolation_passed,
        "errors": errors,
        "latency_s": latency_s,
        "assistant_turns": assistant_chunks,
        "assistant_text": "\n\n".join(assistant_chunks),
    }


def extract_fenced_block(text: str, kind: str) -> tuple[str | None, str]:
    if not text.strip():
        return None, ""
    if kind == "svg":
        pats = [r"```svg\s*\n(.*?)```", r"```xml\s*\n(.*?)```", r"```\s*\n(<svg[\s\S]*?</svg>)\s*```"]
    else:
        pats = [r"```python\s*\n(.*?)```", r"```py\s*\n(.*?)```", r"```\s*\n(.*?)```"]

    for pat in pats:
        m = re.search(pat, text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            code = m.group(1).strip()
            if kind == "svg" and "<svg" not in code.lower():
                continue
            obs = (text[: m.start()] + "\n" + text[m.end() :]).strip()
            return code, obs

    if kind == "svg":
        m = re.search(r"(<svg[\s\S]*?</svg>)", text, flags=re.IGNORECASE)
        if m:
            obs = (text[: m.start()] + "\n" + text[m.end() :]).strip()
            return m.group(1).strip(), obs
    return None, text.strip()


def cmd_extract_prompts(v2_root: Path) -> None:
    exp6_dir = v2_root / "outputs" / "exp6"
    exp7_dir = v2_root / "outputs" / "exp7"
    exp7_dir.mkdir(parents=True, exist_ok=True)

    exp6_convs = {}
    for fn in ["conversations.json", "conversations_complete.json"]:
        exp6_convs.update(json.loads((exp6_dir / fn).read_text(encoding="utf-8")))

    prompts: dict[str, dict] = {}
    for task, exp6_key, kind, target in TASK_TO_EXP6:
        cid = exp6_convs[exp6_key]
        events = read_transcript_events(cid)
        user_ev = next(ev for ev in events if ev.get("type") == "USER_INPUT")
        raw = user_ev["content"]
        clean = re.sub(r"^<USER_REQUEST>\s*", "", raw)
        clean = re.sub(r"\s*</USER_REQUEST>\s*$", "", clean)
        assert "neon" not in clean.lower(), f"Prompt {task} unexpectedly mentions neon!"
        prompts[task] = {
            "task": task,
            "exp6_key": exp6_key,
            "exp6_cid": cid,
            "kind": kind,
            "expected_target": target,
            "prompt": clean,
        }

    out_p = exp7_dir / "canonical_prompts.json"
    out_p.write_text(json.dumps(prompts, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Extracted {len(prompts)} canonical prompts -> {out_p}")
    for t, info in prompts.items():
        print(f"  {t:20s} len={len(info['prompt']):4d} target={info['expected_target']}")


def conv_file(v2_root: Path, slug: str) -> Path:
    return v2_root / "outputs" / "exp7" / f"conversations_{slug}.json"


def cmd_launch(v2_root: Path, model_id: str, slug: str) -> None:
    prompts = json.loads((v2_root / "outputs" / "exp7" / "canonical_prompts.json").read_text(encoding="utf-8"))
    cf = conv_file(v2_root, slug)
    state = json.loads(cf.read_text(encoding="utf-8")) if cf.exists() else {"model_id": model_id, "slug": slug, "tasks": {}}

    for task, info in prompts.items():
        prev = state["tasks"].get(task)
        if prev and prev.get("conversation_id"):
            continue
        payload = {
            "title": f"Exp7 {slug} {task}",
            "model": model_id,
            "tags": ["audio-bench-exp7", slug, task],
            "projectId": "outside-of-project",
            "prompt": [{"text": info["prompt"]}],
        }
        status, body = call_service("CreateConversation", payload)
        cid = body.get("conversation", {}).get("id") if isinstance(body, dict) else None
        state["tasks"][task] = {
            "conversation_id": cid,
            "create_http_status": status,
            "create_error": None if cid else body,
            "retries": 0,
            "previous_cids": [],
        }
        print(f"[{slug}] {task:20s} -> status={status} cid={cid}")

    cf.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_status(v2_root: Path, slug: str) -> dict:
    cf = conv_file(v2_root, slug)
    state = json.loads(cf.read_text(encoding="utf-8"))
    prompts = json.loads((v2_root / "outputs" / "exp7" / "canonical_prompts.json").read_text(encoding="utf-8"))
    summary = {"slug": slug, "model_id": state["model_id"], "idle": 0, "running": 0, "failed_empty": [], "tasks": {}}

    for task, rec in state["tasks"].items():
        cid = rec.get("conversation_id")
        if not cid:
            summary["failed_empty"].append(task)
            summary["tasks"][task] = {"runState": "NO_CID"}
            continue
        _, g = call_service("GetConversation", {"conversationId": cid})
        run_state = g.get("state", {}).get("runState") if isinstance(g, dict) else "UNKNOWN"
        aud = audit_transcript(cid, state["model_id"], prompts[task]["expected_target"])
        has_reply = bool(aud["assistant_text"].strip())
        if run_state == "RUN_STATE_IDLE":
            summary["idle"] += 1
            if not has_reply:
                summary["failed_empty"].append(task)
        else:
            summary["running"] += 1
        summary["tasks"][task] = {
            "cid": cid[:8],
            "runState": run_state,
            "has_reply": has_reply,
            "models": aud["verified_model_ids"],
            "errors": len(aud["errors"]),
        }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def cmd_retry_errors(v2_root: Path, slug: str) -> None:
    cf = conv_file(v2_root, slug)
    state = json.loads(cf.read_text(encoding="utf-8"))
    prompts = json.loads((v2_root / "outputs" / "exp7" / "canonical_prompts.json").read_text(encoding="utf-8"))
    retried = 0
    for task, rec in state["tasks"].items():
        cid = rec.get("conversation_id")
        need_retry = False
        if not cid:
            need_retry = True
        else:
            _, g = call_service("GetConversation", {"conversationId": cid})
            run_state = g.get("state", {}).get("runState") if isinstance(g, dict) else None
            aud = audit_transcript(cid, state["model_id"], prompts[task]["expected_target"])
            if run_state == "RUN_STATE_IDLE" and not aud["assistant_text"].strip():
                need_retry = True
        if need_retry:
            if cid:
                call_service("UpdateConversation", {"conversationId": cid, "annotations": {"archived": True}})
                rec.setdefault("previous_cids", []).append(cid)
            payload = {
                "title": f"Exp7 {slug} {task} retry",
                "model": state["model_id"],
                "tags": ["audio-bench-exp7", slug, task],
                "projectId": "outside-of-project",
                "prompt": [{"text": prompts[task]["prompt"]}],
            }
            status, body = call_service("CreateConversation", payload)
            new_cid = body.get("conversation", {}).get("id") if isinstance(body, dict) else None
            rec["conversation_id"] = new_cid
            rec["create_http_status"] = status
            rec["retries"] = rec.get("retries", 0) + 1
            retried += 1
            print(f"[{slug}] RETRY {task} -> status={status} new_cid={new_cid}")
    cf.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Total retried for {slug}: {retried}")


def cmd_collect(v2_root: Path, slug: str) -> None:
    cf = conv_file(v2_root, slug)
    state = json.loads(cf.read_text(encoding="utf-8"))
    prompts = json.loads((v2_root / "outputs" / "exp7" / "canonical_prompts.json").read_text(encoding="utf-8"))
    out_dir = v2_root / "outputs" / "exp7" / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    audit = {"slug": slug, "model_id": state["model_id"], "tasks": {}}
    for task, rec in state["tasks"].items():
        cid = rec["conversation_id"]
        kind = prompts[task]["kind"]
        expected_target = prompts[task]["expected_target"]
        aud = audit_transcript(cid, state["model_id"], expected_target)
        code, obs = None, aud["assistant_text"].strip()
        for turn_txt in reversed(aud.get("assistant_turns") or [aud["assistant_text"]]):
            c_try, o_try = extract_fenced_block(turn_txt, kind)
            if c_try is not None:
                code, obs = c_try, o_try
                break

        ext = "svg" if kind == "svg" else "py"
        code_path = out_dir / f"{task}.{ext}"
        obs_path = out_dir / f"{task}_observation.txt"
        if code is not None:
            code_path.write_text(code + "\n", encoding="utf-8")
        obs_path.write_text(obs + "\n", encoding="utf-8")

        call_service("UpdateConversation", {"conversationId": cid, "annotations": {"archived": True}})

        audit["tasks"][task] = {
            "conversation_id": cid,
            "retries": rec.get("retries", 0),
            "verified_model_ids": aud["verified_model_ids"],
            "exact_model_match": aud["exact_model_match"],
            "tool_calls_used": aud["tool_calls_used"],
            "expected_target": expected_target,
            "isolation_passed": aud["isolation_passed"],
            "latency_s": aud["latency_s"],
            "errors": aud["errors"],
            "code_extracted": code is not None,
            "code_path": str(code_path) if code is not None else None,
            "observation_path": str(obs_path),
            "observation_preview": obs[:500],
        }
        print(
            f"[{slug}] {task:20s} models={aud['verified_model_ids']} match={aud['exact_model_match']} "
            f"iso={aud['isolation_passed']} code={code is not None} lat={aud['latency_s']}s"
        )

    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")


def run_cmd(cmd: list[str], timeout_s: int = 120) -> dict:
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "runtime_s": round(time.time() - t0, 3),
            "stdout": proc.stdout.strip()[:400],
            "stderr": proc.stderr.strip()[:600],
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "returncode": -1,
            "runtime_s": round(time.time() - t0, 3),
            "stdout": "",
            "stderr": f"Timeout after {timeout_s}s",
        }


def evaluate_model_slug(
    slug: str,
    audit: dict,
    v1: Path,
    v2: Path,
    whisper,
    refs: dict,
) -> dict:
    from PIL import Image
    from exp1_codec_ablation import SR_LIN, click_spike_ratio, eval_t1_row, eval_t3b_row, load_wav, log_spectral_distance, noise_floor_dbfs, normalize_words, word_recall
    from exp2_unseen_melody import decode_band_spectrogram, encode_gt_band_png, evaluate_melody
    from exp6_neon_complete import asr_lang, calc_band_energy_ratio, char_recall_zh

    py = sys.executable
    out_dir = v2 / "outputs" / "exp7" / slug
    results = {
        "model_id": audit["model_id"],
        "slug": slug,
        "tasks": {},
    }

    for task, aud in audit["tasks"].items():
        entry = {
            "conversation_id": aud["conversation_id"],
            "verified_model_ids": aud["verified_model_ids"],
            "exact_model_match": aud["exact_model_match"],
            "isolation_passed": aud["isolation_passed"],
            "latency_s": aud["latency_s"],
            "retries": aud.get("retries", 0),
            "code_extracted": aud["code_extracted"],
            "observation_preview": aud["observation_preview"],
            "one_shot_success": False,
        }
        code_p = Path(aud["code_path"]) if aud.get("code_path") else None
        if not code_p or not code_p.exists():
            entry["execution"] = {"ok": False, "stderr": "No fenced code/SVG extracted"}
            results["tasks"][task] = entry
            continue

        if task == "Exp2_SVG":
            png_raw = out_dir / "exp2_svg_4k_raw.png"
            wav_p = out_dir / "exp2_svg_4k.wav"
            run_r = run_cmd([RSVG_BIN, "-w", "960", "-h", "512", str(code_p), "-o", str(png_raw)])
            entry["execution"] = run_r
            if run_r["ok"] and png_raw.exists():
                try:
                    roi_arr, y_dec, dec_info = decode_band_spectrogram(png_raw, 4000.0, wav_p)
                    m = evaluate_melody(roi_arr, y_dec, 4000.0)
                    m["wav"] = str(wav_p)
                    m["png"] = str(png_raw)
                    m["decode"] = dec_info
                    entry["metrics"] = m
                    entry["one_shot_success"] = True
                except Exception as exc:
                    entry["execution"]["ok"] = False
                    entry["execution"]["stderr"] = str(exc)
        elif task == "Exp2_CodeSynth":
            wav_p = out_dir / "exp2_code_synth.wav"
            png_p = out_dir / "exp2_code_synth_4k.png"
            run_r = run_cmd([py, str(code_p), str(wav_p)])
            entry["execution"] = run_r
            if run_r["ok"] and wav_p.exists():
                try:
                    encode_gt_band_png(wav_p, 4000.0, png_p)
                    roi = __import__("numpy").asarray(Image.open(png_p).convert("L"), dtype=__import__("numpy").float32)
                    y = load_wav(wav_p, sr=44100)
                    m = evaluate_melody(roi, y, 4000.0)
                    m["wav"] = str(wav_p)
                    m["png"] = str(png_p)
                    entry["metrics"] = m
                    entry["one_shot_success"] = True
                except Exception as exc:
                    entry["execution"]["ok"] = False
                    entry["execution"]["stderr"] = str(exc)
        elif task.startswith("T1_"):
            wav_p = out_dir / f"{task.lower()}.wav"
            run_r = run_cmd([py, str(code_p), str(refs["c1_noisy_p"]), str(wav_p)])
            entry["execution"] = run_r
            if run_r["ok"] and wav_p.exists():
                try:
                    entry["metrics"] = eval_t1_row(whisper, wav_p, refs["y1_clean"], refs["c1_ref_words"])
                    entry["one_shot_success"] = True
                except Exception as exc:
                    entry["execution"]["ok"] = False
                    entry["execution"]["stderr"] = str(exc)
        elif task.startswith("T2_"):
            wav_p = out_dir / f"{task.lower()}.wav"
            run_r = run_cmd([py, str(code_p), str(refs["c2_clean_p"]), str(wav_p)])
            entry["execution"] = run_r
            if run_r["ok"] and wav_p.exists():
                try:
                    y = load_wav(wav_p)
                    tr_zh = asr_lang(whisper, wav_p, "zh")
                    entry["metrics"] = {
                        "wav": str(wav_p),
                        "duration_s": round(len(y) / SR_LIN, 3),
                        "speech_band_lsd_0_3k_db": round(log_spectral_distance(y, refs["y2_clean"], fmin=0.0, fmax=3000.0), 3),
                        "hf_2500_8000_ratio": round(calc_band_energy_ratio(y, 2500.0, 8000.0), 4),
                        "ref_hf_2500_8000_ratio": round(refs["ref_hf_ratio"], 4),
                        "noise_floor_dbfs": round(noise_floor_dbfs(y), 3),
                        "asr_transcript": tr_zh,
                        "zh_char_recall": char_recall_zh(refs["c2_ref_text"], tr_zh),
                    }
                    entry["one_shot_success"] = True
                except Exception as exc:
                    entry["execution"]["ok"] = False
                    entry["execution"]["stderr"] = str(exc)
        elif task.startswith("T3a_"):
            wav_p = out_dir / f"{task.lower()}.wav"
            run_r = run_cmd([py, str(code_p), str(refs["c1_clean_p"]), str(wav_p)])
            entry["execution"] = run_r
            if run_r["ok"] and wav_p.exists():
                try:
                    y = load_wav(wav_p)
                    dur = round(len(y) / SR_LIN, 3)
                    tr_en = asr_lang(whisper, wav_p, "en")
                    hyp_w = normalize_words(tr_en)
                    entry["metrics"] = {
                        "wav": str(wav_p),
                        "duration_s": dur,
                        "duration_delta_s": round(dur - refs["c1_orig_dur"], 3),
                        "target_word_removed": "shocked" not in hyp_w,
                        "surrounding_word_recall": word_recall(refs["expected_remaining"], hyp_w),
                        "click_spike_ratio": round(click_spike_ratio(y), 3),
                        "noise_floor_dbfs": round(noise_floor_dbfs(y), 3),
                        "asr_transcript": tr_en,
                    }
                    entry["one_shot_success"] = True
                except Exception as exc:
                    entry["execution"]["ok"] = False
                    entry["execution"]["stderr"] = str(exc)
        elif task.startswith("T3b_"):
            wav_p = out_dir / f"{task.lower()}.wav"
            run_r = run_cmd([py, str(code_p), str(refs["c3_gapped_p"]), str(wav_p)])
            entry["execution"] = run_r
            if run_r["ok"] and wav_p.exists():
                try:
                    entry["metrics"] = eval_t3b_row(whisper, wav_p, refs["y3_clean"], refs["c3_ref_words"], refs["t0"], refs["t1"])
                    entry["one_shot_success"] = True
                except Exception as exc:
                    entry["execution"]["ok"] = False
                    entry["execution"]["stderr"] = str(exc)

        results["tasks"][task] = entry
    return results


def build_neon_from_exp6(v2: Path, prompts: dict) -> dict:
    exp6_a = json.loads((v2 / "outputs" / "exp6" / "exp6_metrics.json").read_text(encoding="utf-8"))
    exp6_c = json.loads((v2 / "outputs" / "exp6" / "exp6_complete_metrics.json").read_text(encoding="utf-8"))

    mapping = {
        "Exp2_SVG": exp6_a["exp6A_svg_spectrogram"]["Arm6A_Neon_SVG"],
        "Exp2_CodeSynth": exp6_a["exp6B_oneshot_synth_code"],
        "T1_Blind_DSP": exp6_a["exp6CD_oneshot_speech_dsp"]["T1_Gemini_4_Neon_Blind_DSP"],
        "T1_Vision_DSP": exp6_a["exp6CD_oneshot_speech_dsp"]["T1_Gemini_4_Neon_Vision_DSP"],
        "T1_NativeAudio_DSP": exp6_a["exp6CD_oneshot_speech_dsp"]["T1_Gemini_4_Neon_NativeAudio_DSP"],
        "T2_Vision_DSP": exp6_c["T2_birdsong"]["T2_Neon_Vision_DSP"],
        "T2_NativeAudio_DSP": exp6_c["T2_birdsong"]["T2_Neon_NativeAudio_DSP"],
        "T3a_Vision_DSP": exp6_c["T3a_delete_word"]["T3a_Neon_Vision_DSP"],
        "T3a_NativeAudio_DSP": exp6_c["T3a_delete_word"]["T3a_Neon_NativeAudio_DSP"],
        "T3b_Vision_DSP": exp6_a["exp6CD_oneshot_speech_dsp"]["T3b_Gemini_4_Neon_Vision_DSP"],
        "T3b_NativeAudio_DSP": exp6_c["T3b_native_audio"],
    }

    tasks = {}
    for task, pinfo in prompts.items():
        cid = pinfo["exp6_cid"]
        aud = audit_transcript(cid, "gemini-4-neon-high", pinfo["expected_target"])
        src = mapping[task]
        met = dict(src["metrics"])
        if "wav" not in met and "wav" in src:
            met["wav"] = src["wav"]
        if "png" not in met and "png" in src:
            met["png"] = src["png"]
        obs_matches = list((v2 / "outputs" / "exp6").glob(f"*{pinfo['exp6_key'].split('_', 1)[1]}*observation.txt"))
        obs_preview = obs_matches[0].read_text(encoding="utf-8")[:500] if obs_matches else aud["assistant_text"][:500]
        tasks[task] = {
            "reused_from": "exp6",
            "conversation_id": cid,
            "verified_model_ids": aud["verified_model_ids"],
            "exact_model_match": aud["exact_model_match"],
            "isolation_passed": aud["isolation_passed"],
            "latency_s": aud["latency_s"],
            "one_shot_success": True,
            "observation_preview": obs_preview,
            "metrics": met,
        }
    return {"model_id": "gemini-4-neon-high", "slug": "neon", "tasks": tasks}


def cmd_evaluate(v1_root: Path, v2_root: Path) -> None:
    from faster_whisper import WhisperModel
    from exp1_codec_ablation import SR_LIN, click_spike_ratio, load_wav, log_spectral_distance, noise_floor_dbfs, normalize_words, word_recall
    from exp6_neon_complete import asr_lang, calc_band_energy_ratio, char_recall_zh

    manifest = json.loads((v1_root / "dataset" / "dataset_manifest.json").read_text(encoding="utf-8"))
    c1_clean_p = Path(manifest["clips"]["clip1_en_clean"]["path"])
    c1_noisy_p = Path(manifest["clips"]["clip1_en_noisy"]["path"])
    c2_clean_p = Path(manifest["clips"]["clip2_zh_clean"]["path"])
    c3_clean_p = Path(manifest["clips"]["clip3_en_clean"]["path"])
    c3_gapped_p = Path(manifest["clips"]["clip3_en_gapped"]["path"])
    t0, t1 = manifest["tasks"]["T3b_inpaint"]["gap_window_s"]

    y1_clean = load_wav(c1_clean_p)
    y2_clean = load_wav(c2_clean_p)
    y3_clean = load_wav(c3_clean_p)
    c1_ref_words = normalize_words(manifest["clips"]["clip1_en_clean"]["transcript"])

    refs = {
        "c1_clean_p": c1_clean_p,
        "c1_noisy_p": c1_noisy_p,
        "c2_clean_p": c2_clean_p,
        "c3_clean_p": c3_clean_p,
        "c3_gapped_p": c3_gapped_p,
        "t0": t0,
        "t1": t1,
        "y1_clean": y1_clean,
        "y2_clean": y2_clean,
        "y3_clean": y3_clean,
        "c1_ref_words": c1_ref_words,
        "c2_ref_text": manifest["clips"]["clip2_zh_clean"]["transcript"],
        "c3_ref_words": normalize_words(manifest["clips"]["clip3_en_clean"]["transcript"]),
        "ref_hf_ratio": calc_band_energy_ratio(y2_clean, 2500.0, 8000.0),
        "c1_orig_dur": round(len(y1_clean) / SR_LIN, 3),
        "expected_remaining": [w for w in c1_ref_words if w != "shocked"],
    }

    whisper = WhisperModel("base", device="cpu", compute_type="int8")
    exp7_dir = v2_root / "outputs" / "exp7"
    prompts = json.loads((exp7_dir / "canonical_prompts.json").read_text(encoding="utf-8"))

    models_out = {
        "neon": build_neon_from_exp6(v2_root, prompts),
    }
    for slug in ["hydrogen", "flash_3_8"]:
        audit = json.loads((exp7_dir / slug / "audit.json").read_text(encoding="utf-8"))
        models_out[slug] = evaluate_model_slug(slug, audit, v1_root, v2_root, whisper, refs)

    # Nano Banana 3 anchors (pull existing v2 + evaluate T2 & T3a v1 WAVs with identical Exp 7 metrics)
    v2_master = json.loads((v2_root / "results" / "v2_metrics.json").read_text(encoding="utf-8"))
    nb3_t2_wav = v1_root / "outputs" / "route1" / "t2_birdsong.wav"
    y_nb3_t2 = load_wav(nb3_t2_wav)
    tr_nb3_t2 = asr_lang(whisper, nb3_t2_wav, "zh")

    nb3_t3a_wav = v1_root / "outputs" / "route1" / "t3a_delete_word.wav"
    y_nb3_t3a = load_wav(nb3_t3a_wav)
    dur_nb3_t3a = round(len(y_nb3_t3a) / SR_LIN, 3)
    tr_nb3_t3a = asr_lang(whisper, nb3_t3a_wav, "en")
    hyp_nb3_t3a = normalize_words(tr_nb3_t3a)

    anchors = {
        "nano_banana_3": {
            "Exp2_8k_AntiGlow": v2_master["exp2_unseen_melody_ablation"]["conditions"]["B_8k_antiglow"]["metrics"],
            "Exp2_4k_AntiGlow_N3": v2_master["exp4_multiseed_variance"]["Exp2_CondD_4k_AntiGlow"]["summary"],
            "Exp2_4k_Ruler": v2_master["exp2_unseen_melody_ablation"]["conditions"]["E_4k_antiglow_ruler"]["metrics"],
            "T1_Linear_GL64_N3": v2_master["exp4_multiseed_variance"]["T1_denoise_GL64"]["summary"],
            "T1_SoftMask_OrigPhase_N3": v2_master["exp4_multiseed_variance"]["T1_denoise_SoftMask"]["summary"],
            "T1_Mel8bit_Vocos": v2_master["exp1_codec_vocoder_ablation"]["T1_denoise"]["Route 1 (Mel8bit+Vocos)"],
            "T2_GL64": {
                "wav": str(nb3_t2_wav),
                "duration_s": round(len(y_nb3_t2) / SR_LIN, 3),
                "speech_band_lsd_0_3k_db": round(log_spectral_distance(y_nb3_t2, y2_clean, fmin=0.0, fmax=3000.0), 3),
                "hf_2500_8000_ratio": round(calc_band_energy_ratio(y_nb3_t2, 2500.0, 8000.0), 4),
                "ref_hf_2500_8000_ratio": round(refs["ref_hf_ratio"], 4),
                "noise_floor_dbfs": round(noise_floor_dbfs(y_nb3_t2), 3),
                "asr_transcript": tr_nb3_t2,
                "zh_char_recall": char_recall_zh(refs["c2_ref_text"], tr_nb3_t2),
            },
            "T3a_GL64": {
                "wav": str(nb3_t3a_wav),
                "duration_s": dur_nb3_t3a,
                "duration_delta_s": round(dur_nb3_t3a - refs["c1_orig_dur"], 3),
                "target_word_removed": "shocked" not in hyp_nb3_t3a,
                "surrounding_word_recall": word_recall(refs["expected_remaining"], hyp_nb3_t3a),
                "click_spike_ratio": round(click_spike_ratio(y_nb3_t3a), 3),
                "noise_floor_dbfs": round(noise_floor_dbfs(y_nb3_t3a), 3),
                "asr_transcript": tr_nb3_t3a,
            },
            "T3b_Linear_GL64": v2_master["exp1_codec_vocoder_ablation"]["T3b_inpaint"]["Route 1 (Linear+GL64)"],
            "T3b_HybridPhase": v2_master["exp1_codec_vocoder_ablation"]["T3b_inpaint"]["Route 1 (Hybrid-Phase Splice)"],
            "T3b_Mel8bit_Vocos": v2_master["exp1_codec_vocoder_ablation"]["T3b_inpaint"]["Route 1 (Mel8bit+Vocos)"],
        },
        "demucs_htdemucs": {
            "model_id": v2_master["exp3_neural_baseline"]["model_id"],
            "T1": v2_master["exp3_neural_baseline"]["metrics"],
        },
    }

    preflight = json.loads((exp7_dir / "preflight.json").read_text(encoding="utf-8"))
    out = {
        "preflight_summary": {
            "verified_models": ["gemini-4-neon-high", "gemini-4-hydrogen-high", "gemini-3.8-flash-tiered"],
            "unavailable_on_plan": ["gemini-3.6-flash", "gemini-3.1-pro"],
            "preflight_path": str(exp7_dir / "preflight.json"),
        },
        "models": models_out,
        "anchors": anchors,
    }
    out_p = exp7_dir / "exp7_metrics.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Exp 7 metrics -> {out_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 7 Multi-Model Fair Arena")
    parser.add_argument("cmd", choices=["extract-prompts", "launch", "status", "retry-errors", "collect", "evaluate"])
    parser.add_argument("--model", default="")
    parser.add_argument("--slug", default="")
    parser.add_argument("--v1-root", default="./data_v1")
    parser.add_argument("--v2-root", default="./outputs_v2")
    args = parser.parse_args()

    v1 = Path(args.v1_root)
    v2 = Path(args.v2_root)
    if args.cmd == "extract-prompts":
        cmd_extract_prompts(v2)
    elif args.cmd == "launch":
        cmd_launch(v2, args.model, args.slug)
    elif args.cmd == "status":
        cmd_status(v2, args.slug)
    elif args.cmd == "retry-errors":
        cmd_retry_errors(v2, args.slug)
    elif args.cmd == "collect":
        cmd_collect(v2, args.slug)
    elif args.cmd == "evaluate":
        cmd_evaluate(v1, v2)


if __name__ == "__main__":
    main()
