from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path
from types import ModuleType

import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "ci" / "slack-report.py"


@pytest.fixture(scope="module")
def report() -> ModuleType:
    spec = importlib.util.spec_from_file_location("slack_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        pytest.param(
            {
                "SCHEDULE_SLACK_THREAD_TS": "1.2",
                "SLACK_CI_REPORT_CHANNEL": "C-report",
                "SLACK_CI_PLAYGROUND_CHANNEL": "C-play",
            },
            ("C-report", "1.2"),
            id="parent-thread",
        ),
        pytest.param(
            {
                "SCHEDULE_SLACK_THREAD_TS": " ",
                "SLACK_CI_REPORT_CHANNEL": "C-report",
                "SLACK_CI_PLAYGROUND_CHANNEL": "C-play",
            },
            ("C-play", None),
            id="blank-thread",
        ),
        pytest.param({"SLACK_CI_PLAYGROUND_CHANNEL": "C-play"}, ("C-play", None), id="standalone"),
    ],
)
def test_destination(report: ModuleType, env: dict[str, str], expected: tuple[str | None, str | None]) -> None:
    assert report.destination(env) == expected


@pytest.mark.parametrize(
    ("states", "expected"),
    [
        pytest.param([], ("⏭️ Not run", 0), id="not-run"),
        pytest.param(["skipped"], ("⏭️ Skipped", 0), id="skipped"),
        pytest.param(["passed", "passed"], ("✅ 2/2 passed", 0), id="passed"),
        pytest.param(["passed", "canceled"], ("❌ 1/2 failed - `s1`", 1), id="canceled-counts-as-failed"),
    ],
)
def test_summarize(report: ModuleType, states: list[str], expected: tuple[str, int]) -> None:
    jobs = [{"label": f":pytest: s{i}", "state": state} for i, state in enumerate(states)]
    assert report.summarize(jobs, ":pytest:") == expected


@pytest.mark.parametrize(
    ("gates_failed", "pytest_failed", "bc_failed", "expected"),
    [
        pytest.param(True, 0, 0, "❌ N - code quality", id="gates"),
        pytest.param(False, 1, 1, "❌ N", id="pytest"),
        pytest.param(False, 0, 1, "❌ N - BC", id="bc"),
        pytest.param(False, 0, 0, "✅ N", id="green"),
    ],
)
def test_title_for(report: ModuleType, gates_failed: bool, pytest_failed: int, bc_failed: int, expected: str) -> None:
    assert (
        report.title_for("N", gates_failed=gates_failed, pytest_failed=pytest_failed, bc_failed=bc_failed) == expected
    )


def test_failure_listing_caps_the_listed_tests(report: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report, "MAX_LISTED_TESTS", 2)
    listing = report.failure_listing({"a": ["t1", "t2"], "b": ["t3"]})
    assert listing == "*3 failed*\n```a\n  t1\n  t2\n... and 1 more```"


def test_failed_tests_without_artifacts_is_empty(report: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise subprocess.CalledProcessError(1, "buildkite-agent")

    monkeypatch.setattr(report.subprocess, "run", refuse)
    assert report.failed_tests() == {}


@pytest.mark.parametrize(
    ("thread", "channel", "expected_threads"),
    [
        pytest.param("1.2", "C-report", ["1.2", "1.2"], id="parent-thread"),
        pytest.param("", "C-play", [None, "9.9"], id="standalone"),
    ],
)
def test_main_posts_where_the_build_reports(
    report: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    thread: str,
    channel: str,
    expected_threads: list[str | None],
) -> None:
    posts: list[dict] = []
    monkeypatch.setattr(
        report, "slack_post", lambda token, payload: posts.append(payload) or {"ok": True, "ts": "9.9"}
    )
    monkeypatch.setattr(
        report, "api_get", lambda path, token: {"jobs": [{"id": "j", "label": ":pytest: llm", "state": "failed"}]}
    )
    monkeypatch.setattr(report, "failed_tests", lambda: {"llm": ["T.test_generate"]})
    for name, value in {
        "OBEDIENTS_API_TOKEN": "t",
        "SLACK_BOT_TOKEN": "t",
        "SLACK_CI_REPORT_CHANNEL": "C-report",
        "SLACK_CI_PLAYGROUND_CHANNEL": "C-play",
        "SCHEDULE_SLACK_THREAD_TS": thread,
        "REBEL_COMPILER_VERSION": "0.0.0.dev0",
        "BUILDKITE_ORGANIZATION_SLUG": "o",
        "BUILDKITE_PIPELINE_SLUG": "p",
        "BUILDKITE_BUILD_NUMBER": "1",
    }.items():
        monkeypatch.setenv(name, value)

    assert report.main() == 0
    assert [p["channel"] for p in posts] == [channel, channel]
    assert [p.get("thread_ts") for p in posts] == expected_threads
    assert report.field("*Compiler*", "`0.0.0.dev0`") in posts[0]["blocks"]
