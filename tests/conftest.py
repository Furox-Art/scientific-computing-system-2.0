"""Shared pytest configuration for the cds2 test suite.

The zero-skip gate lives here: a passing suite must execute every
collected test. The counts come from this module's own report collection
(plus the terminal reporter's stats when present), so the gate holds
even without a terminal reporter, and xfailed tests count as failures
of the gate instead of laundering broken tests into a green run.
"""

from __future__ import annotations

import pytest

_collected: dict[str, int] = {"skipped": 0, "xfailed": 0}


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.skipped:
        if getattr(report, "wasxfail", None):
            _collected["xfailed"] += 1
        else:
            _collected["skipped"] += 1


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    terminal = session.config.pluginmanager.get_plugin("terminalreporter")
    skipped = _collected["skipped"]
    xfailed = _collected["xfailed"]
    if terminal is not None:
        skipped = max(skipped, len(terminal.stats.get("skipped", ())))
        xfailed = max(xfailed, len(terminal.stats.get("xfailed", ())))
    if skipped or xfailed:
        message = f"QUALITY GATE FAILED: {skipped} skipped, {xfailed} xfailed test(s)"
        if terminal is not None:
            terminal.write_sep("!", message)
        else:
            print(message)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
