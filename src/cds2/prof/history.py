"""Append-only benchmark history backed by JSONL files.

Each benchmark run writes one JSON line to ``benchmarks/history/<run_id>.jsonl``
inside a source checkout, or to a per-user data directory when cds2 is
installed as a package. ``BenchHistory`` loads a range of runs into a
``pandas.DataFrame`` for analysis and regression gating.
"""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _user_history_dir_for(os_name: str, plat: str, environ: Mapping[str, str], home: Path) -> Path:
    """Pure user-data-directory selection (no environment access).

    ``LOCALAPPDATA`` / ``APPDATA`` on Windows, ``~/Library/Application
    Support`` on macOS and ``XDG_DATA_HOME`` (or ``~/.local/share``)
    elsewhere. Kept parameterised so every platform branch is unit
    testable on any host.
    """
    app = "cds2"
    if os_name == "nt":
        base = environ.get("LOCALAPPDATA") or environ.get("APPDATA") or str(home)
        return Path(base) / app / "history"
    if plat == "darwin":
        return home / "Library" / "Application Support" / app / "history"
    base = environ.get("XDG_DATA_HOME") or str(home / ".local" / "share")
    return Path(base) / app / "history"


def _default_user_history_dir() -> Path:
    """Per-user history directory for installed (non-checkout) layouts.

    Never points inside the Python environment.
    """
    return _user_history_dir_for(os.name, sys.platform, os.environ, Path.home())


def cpu_model(cpuinfo: Path | None = None) -> str:
    """Best-effort identifier of the CPU this run was measured on.

    Benchmark ratios are only comparable within one hardware class: the same
    commit measured on two different GitHub runner models disagrees by 12-17%
    on the sub-second benchmarks, which is more than the gate's tolerance. The
    gate therefore compares a run only against runs from the same CPU, and calls
    a run that has no peer on this hardware a baseline instead of failing it.

    Returns an empty string when the model cannot be read, which makes the gate
    fall back to comparing everything.
    """
    path = cpuinfo if cpuinfo is not None else Path("/proc/cpuinfo")
    try:
        if path.is_file():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        # /proc/cpuinfo is Linux-only and can be unreadable in sandboxes; the
        # platform.processor() fallback below covers both cases.
        pass
    return platform.processor() or platform.machine()


def _repo_root() -> Path:
    """Walk up until we find the directory containing ``src/cds2``.

    Falls back to the per-user data directory when cds2 runs from an
    installed package (no checkout layout is visible). The fallback never
    resolves inside the Python environment itself.
    """
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "src" / "cds2").is_dir():
            return parent
    return _default_user_history_dir()


def _resolve_git() -> str | None:
    """Absolute git path from PATH, excluding cwd/repo-root plants.

    Bare ``git`` resolves through the child cwd first on Windows, so a
    planted ``git.exe`` in the workspace would shadow the real binary.
    """
    import shutil

    cwd = Path.cwd().resolve()
    root = _repo_root().resolve()
    candidate = shutil.which("git")
    if not candidate:
        return None
    resolved = Path(candidate).resolve()
    if resolved.parent in (cwd, root):
        return None
    return str(resolved)


def _git_commit() -> str:
    git_exe = _resolve_git()
    if git_exe is None:
        return "unknown"
    try:
        out = subprocess.run(
            [git_exe, "rev-parse", "--short", "HEAD"],
            cwd=_repo_root(),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        # OSError covers FileNotFoundError (no git), PermissionError (sandboxed
        # spawn denial, e.g. WinError 5) and any other spawn/pipe failure:
        # recording history must never crash because the commit is unreadable.
        return "unknown"


@dataclasses.dataclass(frozen=True)
class BenchEntry:
    """One benchmark result within a run.

    ``noise`` is the run's own relative measurement uncertainty for this
    benchmark: how far the two halves of its measured rounds disagreed. The
    regression gate widens its band by this much instead of guessing a
    tolerance wide enough for every machine. It defaults to zero so entries
    recorded before the field existed still load.
    """

    name: str
    baseline_library: str
    baseline_seconds: float
    cds2_seconds: float
    noise: float = 0.0

    @property
    def ratio(self) -> float:
        return self.cds2_seconds / self.baseline_seconds if self.baseline_seconds else float("inf")


class BenchHistory:
    """Append-only JSONL history of benchmark runs.

    Constructing an instance never touches the filesystem; the history
    directory is created on first :meth:`append`.

    Args:
        repo_root: path to the repository root. Defaults to the directory
            containing ``src/cds2``, or the per-user data directory when
            cds2 is installed (never inside the Python environment).
        history_dir: path to the history directory. Defaults to
            ``<repo_root>/benchmarks/history`` inside a checkout, or the
            per-user data directory for installed packages.
    """

    def __init__(
        self,
        repo_root: str | Path | None = None,
        history_dir: str | Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root) if repo_root else _repo_root()
        if history_dir is not None:
            self.history_dir = Path(history_dir)
        elif (self.repo_root / "src" / "cds2").is_dir():
            self.history_dir = self.repo_root / "benchmarks" / "history"
        else:
            self.history_dir = self.repo_root

    def _run_path(self, run_id: str) -> Path:
        safe = "".join(c for c in run_id if c.isalnum() or c in "-_")
        if not safe:
            raise ValueError(f"invalid run_id: {run_id!r}")
        return self.history_dir / f"{safe}.jsonl"

    def append(
        self,
        entries: Iterable[BenchEntry | dict[str, Any]],
        run_id: str | None = None,
    ) -> Path:
        """Append a run to the history.

        Creates the history directory on first use. Returns the path
        written to. Each entry is serialized as a JSON object with ``name``,
        ``baseline_library``, ``baseline_seconds``, ``cds2_seconds`` and
        ``ratio``.
        """
        run_id = run_id or datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        from cds2._validation import reject_link_components

        reject_link_components(self.history_dir)
        self.history_dir.mkdir(parents=True, exist_ok=True)
        reject_link_components(self.history_dir)
        path = self._run_path(run_id)
        reject_link_components(path)
        env = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu": cpu_model(),
        }
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "commit": _git_commit(),
            "env": env,
            "entries": [
                dataclasses.asdict(e) if isinstance(e, BenchEntry) else dict(e) for e in entries
            ],
        }
        # Serialize before opening: a dumps failure must not leave an
        # empty run file behind.
        line = json.dumps(record) + "\n"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
        return path

    def load_range(
        self,
        start: str | date | None = None,
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """Load all runs within ``[start, end]`` into a flat DataFrame.

        Each row is one benchmark entry with the run's ``timestamp``,
        ``commit`` and ``env`` joined in. ``start``/``end`` are ISO date
        strings (``YYYY-MM-DD``) or ``date`` objects; ``None`` means unbounded.
        """
        if isinstance(start, date):
            start = start.isoformat()
        if isinstance(end, date):
            end = end.isoformat()

        rows: list[dict[str, Any]] = []
        for path in sorted(self.history_dir.glob("*.jsonl")):
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line, object_pairs_hook=_unique_pairs)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"corrupt history record in {path}: {exc}") from exc
                    except RecursionError as exc:
                        raise ValueError(
                            f"corrupt history record in {path}: nested too deeply"
                        ) from exc
                    if not isinstance(record, dict):
                        raise ValueError(f"invalid history record in {path}")
                    ts = record.get("timestamp", "")
                    if not isinstance(ts, str):
                        raise ValueError(f"invalid history timestamp in {path}")
                    if start and ts < start:
                        continue
                    if end:
                        if len(end) == 10:
                            if ts[:10] > end:
                                continue
                        elif ts > end:
                            continue
                    env = record.get("env", {})
                    if not isinstance(env, dict):
                        raise ValueError(f"invalid history env in {path}")
                    entries = record.get("entries", [])
                    if not isinstance(entries, list):
                        raise ValueError(f"invalid history entries in {path}")
                    for entry in entries:
                        if not isinstance(entry, dict):
                            raise ValueError(f"invalid history entry in {path}")
                        row = dict(entry)
                        row["timestamp"] = ts
                        row["commit"] = record.get("commit", "")
                        row["env"] = env
                        row["cpu"] = env.get("cpu", "")
                        rows.append(row)
        if not rows:
            empty: pd.DataFrame = pd.DataFrame(
                columns=[
                    "timestamp",
                    "commit",
                    "env",
                    "name",
                    "baseline_library",
                    "baseline_seconds",
                    "cds2_seconds",
                    "ratio",
                    "noise",
                    "cpu",
                ]
            )
            return empty
        df: pd.DataFrame = pd.DataFrame(rows)
        if {"ratio", "baseline_seconds", "cds2_seconds"} <= set(df.columns):
            # Never trust a stored ratio: recompute from the timings so a
            # forged/tampered ratio column cannot pass the regression gate.
            baseline = pd.to_numeric(df["baseline_seconds"], errors="coerce")
            cds2_seconds = pd.to_numeric(df["cds2_seconds"], errors="coerce")
            df["ratio"] = cds2_seconds / baseline.where(baseline != 0)
        elif "ratio" not in df.columns:
            df["ratio"] = df["cds2_seconds"] / df["baseline_seconds"]
        if "noise" in df.columns:
            df["noise"] = df["noise"].fillna(0.0)
        else:
            df["noise"] = 0.0
        return df
