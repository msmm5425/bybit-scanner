#!/usr/bin/env python3
"""Shared GitHub Actions cron auto-recovery gate to minimize duplicate runs & quota usage."""

import argparse
import json
import os
import urllib.request
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))


def parse_gh_utc(ts_str):
    if not ts_str:
        return None
    try:
        return datetime.fromisoformat(str(ts_str).replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


def _api_get_json(url, token):
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "bcs-actions-gate",
        },
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _is_media_test_only_run(run_obj, jobs_fetcher):
    """Return True if a workflow_dispatch run in scan.yml is purely a media test job."""
    if str(run_obj.get("event", "")) != "workflow_dispatch":
        return False
    run_id = run_obj.get("id")
    if not run_id:
        return False
    try:
        jobs = (jobs_fetcher(run_id) or {}).get("jobs") or []
    except Exception:
        return False
    job_names = {str(j.get("name", "")).lower() for j in jobs}
    if not job_names:
        return False
    return ("media_test" in job_names or "media test" in job_names) and ("scan" not in job_names)


def evaluate_gate(
    mode,
    event_name,
    run_id,
    runs,
    now_utc=None,
    jobs_fetcher=None,
    min_start_gap_min=215.0,
    weekly_cooldown_hours=18.0,
    trigger_source="manual",
):
    """Return (should_run: bool, reason: str) cleanly with minimal duplicate execution."""
    src = str(trigger_source or "manual").strip().lower()
    if str(event_name) == "workflow_dispatch" and src != "external_cron":
        return True, f"manual workflow_dispatch allowed ({mode})"

    now_u = now_utc or datetime.now(timezone.utc)
    now_kst = now_u.astimezone(KST)
    self_id = str(run_id or "")

    for r in runs or []:
        rid = str(r.get("id") or "")
        if rid == self_id:
            continue
        status = str(r.get("status") or "").lower()
        conclusion = str(r.get("conclusion") or "").lower()
        ts_ref = parse_gh_utc(r.get("run_started_at") or r.get("created_at"))

        if status in ("in_progress", "queued"):
            if mode == "scan" and jobs_fetcher is not None and _is_media_test_only_run(r, jobs_fetcher):
                continue
            # Simultaneous cron race tie-breaker: let earlier (smaller numeric ID) pass if sibling started < 5m ago
            if (
                self_id.isdigit()
                and rid.isdigit()
                and int(rid) > int(self_id)
                and ts_ref is not None
                and (now_u - ts_ref).total_seconds() < 300
            ):
                continue
            return False, f"skip: sibling run {rid} already {status}"

        if status != "completed" or conclusion != "success" or ts_ref is None:
            continue

        if mode == "scan":
            if jobs_fetcher is not None and _is_media_test_only_run(r, jobs_fetcher):
                continue
            age_min = (now_u - ts_ref).total_seconds() / 60.0
            if age_min < float(min_start_gap_min):
                return False, f"skip: scan run {rid} succeeded {age_min:.1f}m ago (< {min_start_gap_min:.0f}m)"

        elif mode == "daily":
            if ts_ref.astimezone(KST).date() == now_kst.date():
                return False, f"skip: daily run {rid} already succeeded on {now_kst.date()} KST"

        elif mode == "weekly":
            if str(r.get("event") or "") != "schedule":
                continue
            age_hours = (now_u - ts_ref).total_seconds() / 3600.0
            if age_hours < float(weekly_cooldown_hours):
                return False, f"skip: weekly schedule run {rid} succeeded {age_hours:.1f}h ago (< {weekly_cooldown_hours:.0f}h)"

    return True, f"run: no recent active or completed duplicate ({mode})"


def _emit_output(should_run, reason):
    out_path = os.environ.get("GITHUB_OUTPUT")
    val = "true" if should_run else "false"
    print(f"[actions_gate] should_run={val} | {reason}")
    if out_path:
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(f"should_run={val}\n")


def main():
    parser = argparse.ArgumentParser(description="Shared GitHub Actions backup-cron gate")
    parser.add_argument("--mode", required=True, choices=["scan", "daily", "weekly"])
    parser.add_argument("--workflow", required=True, help="Workflow filename e.g. scan.yml")
    parser.add_argument("--min-start-gap-min", type=float, default=215.0)
    parser.add_argument("--weekly-cooldown-hours", type=float, default=18.0)
    args = parser.parse_args()

    event_name = os.environ.get("EVENT_NAME", "")
    trigger_source = (os.environ.get("TRIGGER_SOURCE", "") or "manual").strip().lower()
    run_id = os.environ.get("RUN_ID", "")
    repo = os.environ.get("REPO", "")
    token = os.environ.get("GH_TOKEN", "")

    if event_name == "workflow_dispatch" and trigger_source != "external_cron":
        _emit_output(True, f"manual workflow_dispatch ({args.mode})")
        return

    runs = []
    jobs_fetcher = None
    if repo and token:
        try:
            url = f"https://api.github.com/repos/{repo}/actions/workflows/{args.workflow}/runs?per_page=15"
            runs = (_api_get_json(url, token) or {}).get("workflow_runs") or []
            if args.mode == "scan":
                jobs_fetcher = lambda rid: _api_get_json(
                    f"https://api.github.com/repos/{repo}/actions/runs/{rid}/jobs", token
                )
        except Exception as exc:
            _emit_output(True, f"gate API fail-open: {exc}")
            return

    ok, reason = evaluate_gate(
        mode=args.mode,
        event_name=event_name,
        run_id=run_id,
        runs=runs,
        jobs_fetcher=jobs_fetcher,
        min_start_gap_min=args.min_start_gap_min,
        weekly_cooldown_hours=args.weekly_cooldown_hours,
        trigger_source=trigger_source,
    )
    _emit_output(ok, reason)


if __name__ == "__main__":
    main()
