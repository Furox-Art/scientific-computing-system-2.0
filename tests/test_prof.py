"""Tests for cds2.prof profiling, benchmark history and regression gates."""

import platform
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from cds2 import prof
from cds2.prof import gates
from cds2.prof.gates import GateResult, RegressionGate
from cds2.prof.history import BenchEntry, BenchHistory, cpu_model


def _work() -> int:
    total = 0
    for i in range(1000):
        total += i
    return total


class TestProfile:
    def test_profile_returns_statistics(self) -> None:
        result = prof.profile(_work, repeats=3)
        assert result.name == "_work"
        assert result.repeats == 3
        assert result.wall_min <= result.wall_median <= result.wall_max
        assert result.wall_min >= 0.0
        assert result.cpu_min <= result.cpu_median <= result.cpu_max
        assert result.peak_rss_mb >= 0.0

    def test_profile_summary_mentions_name(self) -> None:
        result = prof.profile(_work, repeats=1)
        assert "_work" in result.summary()

    def test_profile_rejects_zero_repeats(self) -> None:
        with pytest.raises(ValueError):
            prof.profile(_work, repeats=0)

    def test_timed_decorator_returns_value_and_profiles(self) -> None:
        @prof.timed
        def add(a: int, b: int) -> int:
            return a + b

        assert add(2, 3) == 5
        last = add.last_profile  # type: ignore[attr-defined]
        assert last.repeats == 1
        assert last.wall_median >= 0.0

    def test_timed_runs_the_wrapped_function_exactly_once(self) -> None:
        calls: list[int] = []

        @prof.timed
        def bump() -> int:
            calls.append(1)
            return len(calls)

        assert bump() == 1
        assert bump() == 2
        assert len(calls) == 2
        assert bump.last_profile.repeats == 1  # type: ignore[attr-defined]

    def test_timed_returns_the_value_of_the_timed_call(self) -> None:
        produced: list[object] = []

        @prof.timed
        def make() -> object:
            value = object()
            produced.append(value)
            return value

        returned = make()
        # The single execution produced exactly one object, and the object the
        # caller received is that same object: not a second invocation's.
        assert len(produced) == 1
        assert returned is produced[0]
        assert make.last_profile.name.endswith("make")  # type: ignore[attr-defined]

    def test_timed_side_effects_happen_once(self) -> None:
        seen: list[str] = []

        @prof.timed
        def record(tag: str) -> str:
            seen.append(tag)
            return tag.upper()

        assert record("a") == "A"
        assert record("b") == "B"
        assert seen == ["a", "b"]

    def test_timed_measures_the_single_call(self) -> None:
        import time as _time

        @prof.timed
        def slow() -> int:
            _time.sleep(0.05)
            return 7

        assert slow() == 7
        last = slow.last_profile  # type: ignore[attr-defined]
        assert last.wall_min == last.wall_median == last.wall_max
        assert last.wall_min >= 0.04
        assert last.peak_rss_mb >= 0.0

    def test_timed_preserves_the_wrapped_metadata(self) -> None:
        @prof.timed
        def documented(x: int) -> int:
            """Docstring."""
            return x

        assert documented.__name__ == "documented"
        assert documented.__doc__ == "Docstring."


class TestBenchHistory:
    def test_append_and_load_roundtrip(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        hist = BenchHistory(history_dir=tmp_path)
        path = hist.append(
            [
                BenchEntry(
                    name="solve", baseline_library="scipy", baseline_seconds=1.0, cds2_seconds=0.9
                )
            ],
            run_id="run-1",
        )
        assert path.exists()
        df = hist.load_range()
        assert len(df) == 1
        assert df.iloc[0]["name"] == "solve"
        assert df.iloc[0]["ratio"] == pytest.approx(0.9)

    def test_append_accepts_plain_dicts(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        hist = BenchHistory(history_dir=tmp_path)
        hist.append(
            [
                {
                    "name": "solve",
                    "baseline_library": "scipy",
                    "baseline_seconds": 2.0,
                    "cds2_seconds": 1.0,
                }
            ],
            run_id="run-1",
        )
        df = hist.load_range()
        assert df.iloc[0]["ratio"] == pytest.approx(0.5)

    def test_empty_history_loads_empty_frame(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        hist = BenchHistory(history_dir=tmp_path)
        df = hist.load_range()
        assert df.empty
        assert "ratio" in df.columns

    def test_date_objects_filter_range(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        hist = BenchHistory(history_dir=tmp_path)
        hist.append(
            [
                BenchEntry(
                    name="solve", baseline_library="s", baseline_seconds=1.0, cds2_seconds=1.0
                )
            ],
            run_id="run-1",
        )
        assert len(hist.load_range(start=date(2000, 1, 1), end=date(2100, 1, 1))) == 1
        assert hist.load_range(start=date(2100, 1, 1)).empty
        assert hist.load_range(end=date(2000, 1, 1)).empty

    def test_bad_lines_fail_closed(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        # A corrupt (e.g. torn) line must fail the load, not silently
        # vanish: skipping it once hid a regressed latest run from the gate.
        hist = BenchHistory(history_dir=tmp_path)
        p = hist.append(
            [
                BenchEntry(
                    name="solve", baseline_library="s", baseline_seconds=1.0, cds2_seconds=1.0
                )
            ],
            run_id="run-1",
        )
        with p.open("a", encoding="utf-8") as fh:
            fh.write("not json\n\n")
        with pytest.raises(ValueError, match="corrupt"):
            hist.load_range()

    def test_invalid_run_id_rejected(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        hist = BenchHistory(history_dir=tmp_path)
        with pytest.raises(ValueError):
            hist.append([], run_id="!!!")

    def test_zero_baseline_ratio_is_inf(self) -> None:
        entry = BenchEntry(name="x", baseline_library="s", baseline_seconds=0.0, cds2_seconds=1.0)
        assert entry.ratio == float("inf")


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


class TestRegressionGate:
    def test_empty_frame_passes_vacuously(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        gate = RegressionGate(history=BenchHistory(history_dir=tmp_path))
        assert gate.check_latest(pd.DataFrame()) == []

    def test_frame_without_name_column_passes_vacuously(self) -> None:
        gate = RegressionGate()
        df = _frame([{"timestamp": "2026-01-01T00:00:00", "ratio": 9.0}])
        assert gate.check_latest(df) == []

    def test_stable_benchmark_passes(self) -> None:
        gate = RegressionGate(tolerance=0.10)
        df = _frame(
            [
                {"name": "solve", "timestamp": "2026-01-01T00:00:00", "ratio": 1.0},
                {"name": "solve", "timestamp": "2026-01-02T00:00:00", "ratio": 1.0},
            ]
        )
        results = gate.check_latest(df)
        assert len(results) == 1
        assert results[0].passed
        assert "PASS" in str(results[0])

    def test_regressed_benchmark_fails_and_raises(self) -> None:
        gate = RegressionGate(tolerance=0.10)
        df = _frame(
            [
                {"name": "solve", "timestamp": "2026-01-01T00:00:00", "ratio": 1.0},
                {"name": "solve", "timestamp": "2026-01-02T00:00:00", "ratio": 5.0},
            ]
        )
        results = gate.check_latest(df)
        assert not results[0].passed
        assert "FAIL" in str(results[0])
        with pytest.raises(AssertionError):
            gate.assert_latest(df)

    def test_name_filter_selects_benchmark(self) -> None:
        gate = RegressionGate(tolerance=0.10)
        df = _frame(
            [
                {"name": "solve", "timestamp": "2026-01-01T00:00:00", "ratio": 1.0},
                {"name": "other", "timestamp": "2026-01-01T00:00:00", "ratio": 5.0},
            ]
        )
        assert [r.name for r in gate.check_latest(df, name="solve")] == ["solve"]

    def test_check_latest_loads_from_history(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        hist = BenchHistory(history_dir=tmp_path)
        hist.append(
            [
                BenchEntry(
                    name="solve", baseline_library="s", baseline_seconds=1.0, cds2_seconds=1.0
                )
            ],
            run_id="run-1",
        )
        gate = RegressionGate(history=hist)
        results = gate.check_latest()
        assert len(results) == 1
        assert results[0].passed

    def test_assert_latest_passes_on_stable(self) -> None:
        gate = RegressionGate(tolerance=0.10)
        df = _frame(
            [
                {"name": "solve", "timestamp": "2026-01-01T00:00:00", "ratio": 1.0},
                {"name": "solve", "timestamp": "2026-01-02T00:00:00", "ratio": 1.0},
            ]
        )
        assert gate.assert_latest(df) is None

    def test_entries_with_explicit_ratio_recomputed(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        # A stored ratio is never trusted: load_range recomputes it from
        # the timings so a forged ratio column cannot pass the gate.
        hist = BenchHistory(history_dir=tmp_path)
        hist.append(
            [
                {
                    "name": "solve",
                    "baseline_library": "s",
                    "baseline_seconds": 1.0,
                    "cds2_seconds": 2.0,
                    "ratio": 9.99,
                }
            ],
            run_id="run-1",
        )
        df = hist.load_range()
        assert df.iloc[0]["ratio"] == pytest.approx(2.0)

    def test_git_commit_unknown_when_git_missing(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        import subprocess

        from cds2.prof import history as history_mod

        def _boom(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise FileNotFoundError("no git")

        monkeypatch.setattr(subprocess, "run", _boom)
        assert history_mod._git_commit() == "unknown"

    def test_git_commit_unknown_when_spawn_denied(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        # Windows sandboxes can deny process creation (WinError 5) even though
        # git exists; history recording must fail soft instead of crashing.
        import subprocess

        from cds2.prof import history as history_mod

        def _denied(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise PermissionError(5, "Access is denied")

        monkeypatch.setattr(subprocess, "run", _denied)
        assert history_mod._git_commit() == "unknown"

    def test_git_commit_unknown_on_oserror(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        import subprocess

        from cds2.prof import history as history_mod

        def _boom(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise OSError("spawn failed")

        monkeypatch.setattr(subprocess, "run", _boom)
        assert history_mod._git_commit() == "unknown"

    def test_git_commit_returns_stripped_short_head(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        import subprocess

        from cds2.prof import history as history_mod

        def _ok(*args, **kwargs):  # type: ignore[no-untyped-def]
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout="abc1234\n", stderr=""
            )

        monkeypatch.setattr(subprocess, "run", _ok)
        assert history_mod._git_commit() == "abc1234"

    def test_invalid_parameters_rejected(self) -> None:
        with pytest.raises(ValueError):
            RegressionGate(tolerance=-0.1)
        with pytest.raises(ValueError):
            RegressionGate(lookback=0)

    def test_empty_series_band_is_tolerance_floor(self) -> None:
        gate = RegressionGate(tolerance=0.10)
        assert gate._band(pd.Series(dtype=float)) == pytest.approx(1.10)

    def test_empty_series_lower_band_is_tolerance_floor(self) -> None:
        gate = RegressionGate(tolerance=0.10)
        assert gate._lower_band(pd.Series(dtype=float)) == pytest.approx(1 / 1.10)

    def test_band_is_fitted_on_the_runs_before_the_latest(self) -> None:
        # A gradual drift must fail. Fitting the band on a window that still
        # contains the latest ratio re-centres it on the drift and passes.
        gate = RegressionGate(tolerance=0.10)
        df = _frame(
            [
                {"name": "solve", "timestamp": f"2026-01-0{i}T00:00:00", "ratio": r}
                for i, r in enumerate([1.00, 1.05, 1.10, 1.15, 1.20], start=1)
            ]
        )
        results = gate.check_latest(df)
        assert len(results) == 1
        assert not results[0].passed
        assert results[0].latest_ratio == pytest.approx(1.20)
        assert results[0].lower_limit == pytest.approx(1.075 / 1.10)
        assert results[0].limit == pytest.approx(1.075 * 1.10)
        with pytest.raises(AssertionError):
            gate.assert_latest(df)

    def test_identical_profile_passes(self) -> None:
        gate = RegressionGate(tolerance=0.10)
        df = _frame(
            [
                {"name": "solve", "timestamp": "2026-01-01T00:00:00", "ratio": 0.95},
                {"name": "solve", "timestamp": "2026-01-02T00:00:00", "ratio": 0.95},
                {"name": "solve", "timestamp": "2026-01-03T00:00:00", "ratio": 0.95},
            ]
        )
        results = gate.check_latest(df)
        assert len(results) == 1
        assert results[0].passed
        assert gate.assert_latest(df) is None

    def test_suspicious_speedup_fails_in_both_directions(self) -> None:
        gate = RegressionGate(tolerance=0.10)
        df = _frame(
            [
                {"name": "solve", "timestamp": "2026-01-01T00:00:00", "ratio": 1.0},
                {"name": "solve", "timestamp": "2026-01-02T00:00:00", "ratio": 1.0},
                {"name": "solve", "timestamp": "2026-01-03T00:00:00", "ratio": 0.5},
            ]
        )
        results = gate.check_latest(df)
        assert not results[0].passed
        assert results[0].latest_ratio < results[0].lower_limit
        with pytest.raises(AssertionError):
            gate.assert_latest(df)

    def test_first_run_has_no_baseline_and_passes_vacuously(self) -> None:
        gate = RegressionGate(tolerance=0.10)
        df = _frame([{"name": "solve", "timestamp": "2026-01-01T00:00:00", "ratio": 42.0}])
        results = gate.check_latest(df)
        assert len(results) == 1
        assert results[0].passed
        assert results[0].lower_limit is None
        assert "no prior baseline" in str(results[0])

    def test_lookback_limits_the_baseline_window(self) -> None:
        gate = RegressionGate(tolerance=0.10, lookback=2)
        df = _frame(
            [
                {"name": "solve", "timestamp": "2026-01-01T00:00:00", "ratio": 1.0},
                {"name": "solve", "timestamp": "2026-01-02T00:00:00", "ratio": 1.0},
                {"name": "solve", "timestamp": "2026-01-03T00:00:00", "ratio": 1.0},
                {"name": "solve", "timestamp": "2026-01-04T00:00:00", "ratio": 1.0},
                {"name": "solve", "timestamp": "2026-01-05T00:00:00", "ratio": 1.30},
            ]
        )
        results = gate.check_latest(df)
        # Only the two runs immediately before the latest one fit the band.
        assert results[0].limit == pytest.approx(1.10)
        assert not results[0].passed

    def test_gate_result_str(self) -> None:
        assert "PASS" in str(GateResult(name="a", latest_ratio=1.0, limit=1.1, passed=True))

    def test_gate_result_str_reports_the_band(self) -> None:
        line = str(
            GateResult(
                name="a",
                latest_ratio=1.0,
                limit=1.1,
                passed=True,
                lower_limit=0.909,
            )
        )
        assert "[0.909, 1.100]" in line
        assert "PASS" in line

    def test_pytest_plugin_hooks(self) -> None:
        seen: dict = {}

        class Parser:
            def addoption(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
                seen.update(kwargs)

        gates.pytest_addoption(Parser())  # type: ignore[arg-type]
        assert seen["default"] is False

        class Config:
            def __init__(self, flag: bool):
                self.flag = flag

            def getoption(self, name: str) -> bool:  # type: ignore[no-untyped-def]
                return self.flag

        class Item:
            def __init__(self, keywords=None) -> None:  # type: ignore[no-untyped-def]
                self.keywords = keywords if keywords is not None else {"regression": True}
                self.markers: list = []

            def add_marker(self, marker) -> None:  # type: ignore[no-untyped-def]
                self.markers.append(marker)

        items = [Item(), Item(), Item(keywords={"other": True})]
        gates.pytest_collection_modifyitems(Config(False), items)  # type: ignore[arg-type]
        assert len(items[0].markers) == 1
        assert len(items[1].markers) == 1
        assert items[2].markers == []
        items = [Item()]
        gates.pytest_collection_modifyitems(Config(True), items)  # type: ignore[arg-type]
        assert items[0].markers == []


class TestGpuSoftDependency:
    def test_gpu_reports_unavailable_without_cupy(self) -> None:
        from cds2 import gpu

        assert gpu.is_available() is False

    def test_ensure_cupy_raises_helpful_error(self) -> None:
        from cds2 import gpu
        from cds2.gpu import linalg as gpu_linalg
        from cds2.gpu import montecarlo as gpu_montecarlo
        from cds2.gpu import signal as gpu_signal

        with pytest.raises(RuntimeError, match="CuPy"):
            gpu.cupy()
        # synchronize() is a no-op when CuPy is absent
        assert gpu.synchronize() is None
        with pytest.raises(RuntimeError, match="CuPy"):
            gpu_linalg.solve([[1.0]], [1.0])
        with pytest.raises(RuntimeError, match="CuPy"):
            gpu_signal.fft([1.0, 2.0])
        with pytest.raises(RuntimeError, match="CuPy"):
            gpu_montecarlo.pi_estimate(n_samples=100)


def _entry() -> BenchEntry:
    return BenchEntry(name="solve", baseline_library="s", baseline_seconds=1.0, cds2_seconds=1.0)


class TestBenchHistoryPathBoundary:
    """Construction must never mutate the filesystem; installed layouts must
    never resolve history storage inside the Python environment."""

    def test_init_creates_nothing_until_append(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        target = tmp_path / "nested" / "history"
        hist = BenchHistory(history_dir=target)
        assert not target.exists()
        path = hist.append([_entry()], run_id="run-1")
        assert path.exists()
        assert path.parent == target

    def test_load_range_on_missing_dir_reads_empty_without_creating(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        target = tmp_path / "missing"
        hist = BenchHistory(history_dir=target)
        assert hist.load_range().empty
        assert not target.exists()

    def test_repo_root_checkout_defaults_to_benchmarks_history(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        (tmp_path / "src" / "cds2").mkdir(parents=True)
        hist = BenchHistory(repo_root=tmp_path)
        assert hist.repo_root == tmp_path
        assert hist.history_dir == tmp_path / "benchmarks" / "history"

    def test_repo_root_without_checkout_uses_root_itself(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        hist = BenchHistory(repo_root=tmp_path)
        assert hist.history_dir == tmp_path
        assert not (tmp_path / "benchmarks").exists()

    def test_repo_root_fallback_never_points_inside_prefix(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        from cds2.prof import history as history_mod

        monkeypatch.setattr(Path, "is_dir", lambda self: False)
        root = history_mod._repo_root()
        assert root == history_mod._default_user_history_dir()
        assert Path(sys.prefix) not in root.parents
        assert root != Path(sys.prefix)

    def test_user_history_dir_windows_branches(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        from cds2.prof import history as history_mod

        pick = history_mod._user_history_dir_for
        assert pick("nt", "win32", {"LOCALAPPDATA": str(tmp_path / "local")}, tmp_path) == (
            tmp_path / "local" / "cds2" / "history"
        )
        assert pick("nt", "win32", {"APPDATA": str(tmp_path / "roaming")}, tmp_path) == (
            tmp_path / "roaming" / "cds2" / "history"
        )
        assert pick("nt", "win32", {}, tmp_path) == (tmp_path / "cds2" / "history")

    def test_user_history_dir_macos(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        from cds2.prof import history as history_mod

        assert history_mod._user_history_dir_for("posix", "darwin", {}, tmp_path) == (
            tmp_path / "Library" / "Application Support" / "cds2" / "history"
        )

    def test_user_history_dir_xdg(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        from cds2.prof import history as history_mod

        pick = history_mod._user_history_dir_for
        assert pick("posix", "linux", {"XDG_DATA_HOME": str(tmp_path / "xdg")}, tmp_path) == (
            tmp_path / "xdg" / "cds2" / "history"
        )
        assert pick("posix", "linux", {}, tmp_path) == (
            tmp_path / ".local" / "share" / "cds2" / "history"
        )

    def test_default_user_history_dir_uses_live_environment(self) -> None:
        from cds2.prof import history as history_mod

        current = history_mod._default_user_history_dir()
        assert current.name == "history"
        assert current.parent.name == "cds2"
        assert Path(sys.prefix) not in current.parents


class TestCpuModel:
    """The run records which CPU class it belongs to."""

    @staticmethod
    def _fallback() -> str:
        return platform.processor() or platform.machine()

    def test_the_linux_cpuinfo_model_name_is_read(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        cpuinfo = tmp_path / "cpuinfo"
        cpuinfo.write_text(
            "processor: 0\nmodel name: Example Runner CPU @ 2.90GHz\n", encoding="utf-8"
        )
        assert cpu_model(cpuinfo) == "Example Runner CPU @ 2.90GHz"

    def test_an_unreadable_cpuinfo_falls_back_to_platform(self, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        cpuinfo = tmp_path / "cpuinfo"
        cpuinfo.write_text("model name: Example CPU\n", encoding="utf-8")

        def denied(self, **kwargs):  # type: ignore[no-untyped-def]
            raise OSError("permission denied")

        monkeypatch.setattr(Path, "read_text", denied)
        assert cpu_model(cpuinfo) == self._fallback()

    def test_a_missing_cpuinfo_falls_back_to_platform(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        assert cpu_model(tmp_path / "absent") == self._fallback()

    def test_a_cpuinfo_without_a_model_name_falls_back(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        cpuinfo = tmp_path / "cpuinfo"
        cpuinfo.write_text("processor: 0\n", encoding="utf-8")
        assert cpu_model(cpuinfo) == self._fallback()
