#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path


API = "https://obedients-api.k8s.rebellions.in/v2/organizations"
SLACK_API = "https://slack.com/api/chat.postMessage"
FAILED_STATES = {"failed", "broken", "canceled"}
GATE_PREFIXES = (":mag:", ":page_facing_up:")
MAX_LISTED_TESTS = 100


def api_get(path: str, token: str) -> dict:
    req = urllib.request.Request(f"{API}/{path}", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def slack_post(token: str, payload: dict) -> dict:
    req = urllib.request.Request(
        SLACK_API,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=utf-8"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def pinned_version(path: str, pattern: str) -> str:
    try:
        match = re.search(pattern, Path(path).read_text())
    except OSError:
        return "unknown"
    return match[1] if match else "unknown"


def destination(env: Mapping[str, str]) -> tuple[str | None, str | None]:
    if thread := env.get("SCHEDULE_SLACK_THREAD_TS", "").strip():
        return env.get("SLACK_CI_REPORT_CHANNEL"), thread
    return env.get("SLACK_CI_PLAYGROUND_CHANNEL"), None


def failed_tests() -> dict[str, list[str]]:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            subprocess.run(
                ["buildkite-agent", "artifact", "download", "junit-*.xml", tmp],
                check=True,
                capture_output=True,
                timeout=120,
            )
        except (OSError, subprocess.SubprocessError):
            return {}
        groups: dict[str, set[str]] = {}
        for path in Path(tmp).rglob("junit-*.xml"):
            try:
                # nosemgrep: python.lang.security.use-defused-xml-parse.use-defused-xml-parse
                root = ET.parse(path).getroot()
            except ET.ParseError:
                continue
            for suite in root.iter("testsuite"):
                step = re.sub(r"^:[\w+-]+:\s*", "", suite.get("name") or path.stem)
                for case in suite.iter("testcase"):
                    if case.find("failure") is None and case.find("error") is None:
                        continue
                    cls = (case.get("classname") or "").rsplit(".", 1)[-1]
                    name = f"{cls}.{case.get('name')}" if cls else case.get("name", "?")
                    groups.setdefault(step, set()).add(name)
    return {step: sorted(names) for step, names in sorted(groups.items())}


def summarize(jobs: list[dict], prefix: str) -> tuple[str, int]:
    picked = [j for j in jobs if (j.get("label") or "").startswith(prefix)]
    if not picked:
        return "⏭️ Not run", 0
    ran = [j for j in picked if j.get("state") != "skipped"]
    if not ran:
        return "⏭️ Skipped", 0
    failed = [j for j in ran if j.get("state") in FAILED_STATES]
    if failed:
        names = ", ".join(sorted(j["label"].split(": ", 1)[-1] for j in failed))
        return f"❌ {len(failed)}/{len(ran)} failed - `{names}`", len(failed)
    return f"✅ {len(ran)}/{len(ran)} passed", 0


def title_for(base: str, *, gates_failed: bool, pytest_failed: int, bc_failed: int) -> str:
    match gates_failed, pytest_failed, bc_failed:
        case True, _, _:
            return f"❌ {base} - code quality"
        case _, 0, 0:
            return f"✅ {base}"
        case _, 0, _:
            return f"❌ {base} - BC"
        case _:
            return f"❌ {base}"


def failure_listing(tests: dict[str, list[str]]) -> str:
    total = sum(map(len, tests.values()))
    lines: list[str] = []
    shown = 0
    for step, names in tests.items():
        if shown >= MAX_LISTED_TESTS:
            break
        kept = names[: MAX_LISTED_TESTS - shown]
        lines += [step, *(f"  {name}" for name in kept)]
        shown += len(kept)
    if shown < total:
        lines.append(f"... and {total - shown} more")
    return f"*{total} failed*\n```" + "\n".join(lines) + "```"


def field(key: str, value: str) -> dict:
    return {"type": "section", "fields": [{"type": "mrkdwn", "text": key}, {"type": "mrkdwn", "text": value}]}


def main() -> int:
    env = os.environ
    token = env.get("OBEDIENTS_API_TOKEN")
    slack_token = env.get("SLACK_BOT_TOKEN")
    channel, thread = destination(env)
    if not (token and slack_token and channel):
        print("OBEDIENTS_API_TOKEN, SLACK_BOT_TOKEN or the channel is unset", file=sys.stderr)
        return 1

    org, pipeline, number = (
        env["BUILDKITE_ORGANIZATION_SLUG"],
        env["BUILDKITE_PIPELINE_SLUG"],
        env["BUILDKITE_BUILD_NUMBER"],
    )
    build = api_get(f"{org}/pipelines/{pipeline}/builds/{number}", token)
    me = env.get("BUILDKITE_JOB_ID")
    jobs = [j for j in build.get("jobs", []) if j.get("id") != me]

    pytest_status, pytest_failed = summarize(jobs, ":pytest:")
    bc_status, bc_failed = summarize(jobs, ":rewind:")
    gates_failed = any(
        (j.get("label") or "").startswith(GATE_PREFIXES) and j.get("state") in {"failed", "broken"} for j in jobs
    )
    title = title_for(
        env.get("SLACK_TITLE", "Optimum-RBLN Nightly"),
        gates_failed=gates_failed,
        pytest_failed=pytest_failed,
        bc_failed=bc_failed,
    )

    commit = build.get("commit", "")[:8]
    repo = env.get("BUILDKITE_REPO", "").removesuffix(".git").split("github.com")[-1].lstrip(":/")
    compiler = env.get("REBEL_COMPILER_VERSION") or pinned_version(
        ".github/version.yaml", r"rebel_compiler_version:\s*(\S+)"
    )
    blocks = [
        {"type": "header", "text": {"type": "plain_text", "text": title}},
        field("*Commit*", f"<https://github.com/{repo}/commit/{commit}|{commit}>"),
        field("*Build*", f"<{build.get('web_url', '')}|View Details>"),
        field("*Compiler*", f"`{compiler}`"),
        field("*Transformers*", "`" + pinned_version("pyproject.toml", r'"transformers[<>=]{2}([^",]+)') + "`"),
        field("*Diffusers*", "`" + pinned_version("pyproject.toml", r'"diffusers[<>=]{2}([^",]+)') + "`"),
        {"type": "divider"},
        field("*Pytest*", pytest_status),
        field("*BC*", bc_status),
    ]

    tests = failed_tests() if pytest_failed or bc_failed else {}
    print(f"{title}\n  pytest: {pytest_status}\n  BC: {bc_status}")
    for step, names in tests.items():
        print(f"    {step}", *(f"      {name}" for name in names), sep="\n")

    threaded = {"thread_ts": thread} if thread else {}
    body = slack_post(slack_token, {"channel": channel, "text": title, "blocks": blocks} | threaded)
    if not body.get("ok"):
        print(f"Slack refused the message: {body.get('error')}", file=sys.stderr)
        return 1

    if tests:
        reply = slack_post(
            slack_token, {"channel": channel, "thread_ts": thread or body["ts"], "text": failure_listing(tests)}
        )
        if not reply.get("ok"):
            print(f"Slack refused the thread reply: {reply.get('error')}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
