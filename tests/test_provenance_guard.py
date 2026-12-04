"""Tests for ``tools/check_provenance_claims.py``.

The guard exists to stop the documentation from claiming provenance the
registries do not serve, and to stop it from going stale when a release lands.
A guard that only ever returns "clean" is worthless, so the tests below drive
the failure paths explicitly: a false affirmative claim, a stale range, a stale
negative, an inconclusive probe and a malformed registry answer must all fail.

Every test but one stays offline. The live probes are replaced by
``PYPI_SNAPSHOT``/``NPM_SNAPSHOT``, a frozen copy of what the registries actually
served on 2026-12-04. The repository's own documentation is checked against that
snapshot, so a false attestation claim written into README.md, SECURITY.md or
docs/ makes ``test_repository_docs_match_the_measured_registries`` fail. Refresh
the snapshot when a release lands; the ``provenance-claims`` CI job re-measures
the registries for real.

A frozen snapshot is only worth something while it still equals reality. So
exactly one test here, ``test_frozen_snapshot_matches_the_live_registries``,
does touch the network on purpose: it re-measures both registries and fails the
moment they disagree with the recorded snapshot. Without it the snapshot could
drift away from the registries unnoticed, every other test in this module would
keep passing, and nobody could tell whether this file still checks anything.
That test is the single exception; everything else stays hermetic and offline.
"""

from __future__ import annotations

import importlib.util
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_guard():
    spec = importlib.util.spec_from_file_location(
        "check_provenance_claims", ROOT / "tools" / "check_provenance_claims.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_provenance_claims"] = module
    spec.loader.exec_module(module)
    return module


guard = _load_guard()

# Measured live on 2026-12-04 and re-measured live the same day with identical
# results: every published file's per-file PyPI /provenance endpoint, and every
# published npm version's attestations endpoint.
# ``test_frozen_snapshot_matches_the_live_registries`` keeps these two mappings
# honest by re-measuring the registries for real.
PYPI_SNAPSHOT: dict[str, bool] = {
    "4.0.0": False,
    "4.2.0": False,
    "5.0.0": False,
    "5.1.0": True,
    "5.2.0": True,
    "5.2.1": True,
    "5.2.2": True,
    "5.2.3": True,
    "5.2.4": True,
    "5.2.5": True,
    "5.2.6": True,
    "5.3.0": True,
    "5.4.0": True,
    "5.4.1": True,
    "5.4.2": True,
    "5.4.3": True,
    "5.4.4": True,
    "5.4.5": True,
    "5.4.6": True,
    "5.5.0": True,
    "5.5.1": True,
}

NPM_SNAPSHOT: dict[str, bool] = {
    "2.0.0": False,
    "5.2.5": False,
    "5.2.6": False,
    "5.3.0": False,
    "5.4.0": False,
    "5.4.1": False,
    "5.4.2": False,
    "5.4.3": False,
    "5.4.4": False,
    "5.4.5": True,
    "5.4.6": True,
    "5.5.0": True,
    "5.5.1": True,
}

# A documentation body that states a true PyPI range and nothing else.
TRUE_RANGE_DOC = (
    "**PyPI is attested.** Every file of every PyPI release from `5.1.0` through "
    "`5.5.1` carries a PEP 740 provenance attestation.\n"
)


def _registry(monkeypatch, pypi: dict[str, bool] | None = None, npm: dict[str, bool] | None = None):
    monkeypatch.setattr(
        guard, "measure_pypi", lambda: dict(PYPI_SNAPSHOT if pypi is None else pypi)
    )
    monkeypatch.setattr(guard, "measure_npm", lambda: dict(NPM_SNAPSHOT if npm is None else npm))


def _docs(
    monkeypatch,
    tmp_path: Path,
    files: dict[str, str],
    *,
    scanned: tuple[str, ...] = ("README.md",),
    required: tuple[str, ...] = (),
    negative: tuple[str, ...] = (),
) -> None:
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(guard, "ROOT", tmp_path)
    monkeypatch.setattr(guard, "SCANNED_DOCS", scanned)
    monkeypatch.setattr(guard, "WATCHED_DOCS", scanned)
    monkeypatch.setattr(guard, "REQUIRED_CLAIM_FILES", required)
    monkeypatch.setattr(guard, "REQUIRED_NEGATIVE_FILES", negative)


class _Response:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


# --------------------------------------------------------------------------- #
# The repository's own documentation
# --------------------------------------------------------------------------- #


def test_repository_docs_pass_the_text_scan() -> None:
    """The committed docs must satisfy the offline text checks."""
    assert guard.scan_texts() == []


def test_repository_docs_match_the_measured_registries(monkeypatch) -> None:
    """The committed docs must match what the registries actually serve.

    This is the test that catches a false attestation claim written into the
    documentation: the claim is bound to the versions it names and probed.
    """
    _registry(monkeypatch)
    problems, _notes = guard.scan_live()
    assert problems == [], problems


def test_main_passes_on_the_repository_docs(monkeypatch) -> None:
    _registry(monkeypatch)
    assert guard.main([]) == 0


# --------------------------------------------------------------------------- #
# The snapshot itself, measured live
# --------------------------------------------------------------------------- #


def test_frozen_snapshot_matches_the_live_registries() -> None:
    """The recorded snapshot must still be what the registries serve.

    Every other test in this module treats ``PYPI_SNAPSHOT``/``NPM_SNAPSHOT``
    as the registries. That substitution is only sound while the snapshot still
    equals reality, so this test drops it and measures both registries for real.
    A new release, a published file that lost its attestation, or an npm version
    that gained one all fail here and name the versions that moved, which is what
    turns a frozen snapshot into a guard instead of a snapshot that quietly
    passes forever. The guard fails closed, so an unreachable or inconclusive
    registry is a failure too rather than a silent pass.
    """
    assert guard.measure_pypi() == PYPI_SNAPSHOT, (
        "PYPI_SNAPSHOT no longer matches what pypi.org serves: refresh the "
        "snapshot from the live registries"
    )
    assert guard.measure_npm() == NPM_SNAPSHOT, (
        "NPM_SNAPSHOT no longer matches what registry.npmjs.org serves: refresh "
        "the snapshot from the live registries"
    )


def test_repository_claims_are_all_bound_to_a_probe() -> None:
    """No affirmative claim may be silently skipped."""
    claims = guard.affirmative_claims()
    assert claims, "the docs are expected to state the attested state"
    for claim in claims:
        raw = (guard.ROOT / claim.doc).read_text(encoding="utf-8")
        paragraph = guard._paragraph_of(raw, claim.offset)
        bound = (
            bool(claim.versions)
            or guard.RANGE_RE.search(paragraph) is not None
            or guard.NPM_FIRST_RE.search(paragraph) is not None
        )
        assert bound, f"{claim.doc}:{claim.line} is an unbound provenance claim"


def test_documented_claims_are_extracted_from_the_repository() -> None:
    ranges, firsts = guard.documented_claims()
    assert ranges, "no documented PyPI attestation range was found"
    assert firsts, "no documented first-attested npm version was found"
    assert any(claim.registry in ("pypi", "both") for claim in ranges)
    for claim in ranges:
        assert guard._version_key(claim.low) < guard._version_key(claim.high)
    for claim in firsts:
        assert guard._version_key(claim.version) >= (5, 0, 0)


# --------------------------------------------------------------------------- #
# False affirmative claims
# --------------------------------------------------------------------------- #


def test_false_version_claim_is_rejected(monkeypatch, tmp_path: Path) -> None:
    """A versioned sentence must be probed, never skipped."""
    _docs(
        monkeypatch,
        tmp_path,
        {
            "README.md": (
                "## Bogus\n\nThe `4.0.0` sdist is attested and carries a PEP 740 "
                "provenance attestation; so is `9.9.9`.\n"
            )
        },
    )
    _registry(monkeypatch)
    claims = guard.affirmative_claims()
    assert claims, "the sentence must be detected, not skipped"
    assert all(claim.versions == ("4.0.0", "9.9.9") for claim in claims), claims
    problems, _notes = guard.scan_live()
    assert any("4.0.0" in problem for problem in problems), problems
    assert any("9.9.9" in problem for problem in problems), problems
    assert guard.main([]) == 1


def test_false_claim_for_an_unpublished_version_is_rejected(monkeypatch, tmp_path: Path) -> None:
    _docs(
        monkeypatch,
        tmp_path,
        {"README.md": "The npm release `9.9.9` is attested.\n"},
    )
    _registry(monkeypatch)
    problems, _notes = guard.scan_live()
    assert any("does not publish that version" in problem for problem in problems), problems


def test_blanket_claim_without_a_version_is_rejected(monkeypatch, tmp_path: Path) -> None:
    _docs(monkeypatch, tmp_path, {"README.md": "Every published release is attested.\n"})
    problems = guard.scan_texts()
    assert any("names no version" in problem for problem in problems), problems


def test_blanket_claim_bound_to_a_documented_range_is_accepted(monkeypatch, tmp_path: Path) -> None:
    _docs(monkeypatch, tmp_path, {"README.md": TRUE_RANGE_DOC})
    _registry(monkeypatch)
    assert guard.scan_texts() == []
    problems, _notes = guard.scan_live()
    assert problems == [], problems


# --------------------------------------------------------------------------- #
# Ranges, including every range in a file
# --------------------------------------------------------------------------- #


def test_every_range_in_a_file_is_extracted(monkeypatch, tmp_path: Path) -> None:
    _docs(
        monkeypatch,
        tmp_path,
        {
            "README.md": (
                TRUE_RANGE_DOC
                + "\nPyPI again: every file from `5.1.0` through `5.2.0` carries a PEP 740 "
                "provenance attestation.\n"
            )
        },
    )
    ranges, _firsts = guard.documented_claims()
    assert [(claim.low, claim.high) for claim in ranges] == [("5.1.0", "5.5.1"), ("5.1.0", "5.2.0")]


def test_second_range_in_a_file_is_verified(monkeypatch, tmp_path: Path) -> None:
    """Only the first range of a file may not be the only one checked."""
    _docs(
        monkeypatch,
        tmp_path,
        {
            "README.md": (
                TRUE_RANGE_DOC
                + "\nPyPI again: every file from `5.1.0` through `5.2.0` carries a PEP 740 "
                "provenance attestation.\n"
            )
        },
    )
    _registry(monkeypatch)
    problems, _notes = guard.scan_live()
    assert any("5.1.0..5.2.0" in problem for problem in problems), problems


def test_stale_pypi_range_is_rejected(monkeypatch, tmp_path: Path) -> None:
    """A newer attested release outside the documented range must fail."""
    _docs(monkeypatch, tmp_path, {"README.md": TRUE_RANGE_DOC})
    _registry(monkeypatch, pypi={**PYPI_SNAPSHOT, "5.6.0": True})
    problems, _notes = guard.scan_live()
    assert any("fall outside it" in problem and "5.6.0" in problem for problem in problems), (
        problems
    )


def test_unattested_version_inside_the_claimed_range_is_rejected(
    monkeypatch, tmp_path: Path
) -> None:
    _docs(monkeypatch, tmp_path, {"README.md": TRUE_RANGE_DOC})
    _registry(monkeypatch, pypi={**PYPI_SNAPSHOT, "5.3.0": False})
    problems, _notes = guard.scan_live()
    assert any("these are not" in problem and "5.3.0" in problem for problem in problems), problems


def test_inverted_range_is_rejected(monkeypatch, tmp_path: Path) -> None:
    _docs(
        monkeypatch,
        tmp_path,
        {
            "README.md": (
                "Every file of every PyPI release from `5.5.1` through `5.1.0` carries a "
                "PEP 740 provenance attestation.\n"
            )
        },
    )
    _registry(monkeypatch)
    problems, _notes = guard.scan_live()
    assert any("inverted" in problem for problem in problems), problems


def test_missing_pypi_range_claim_is_reported(monkeypatch, tmp_path: Path) -> None:
    _docs(
        monkeypatch,
        tmp_path,
        {"README.md": "Attestation is discussed here.\n"},
        scanned=(),
        required=("README.md",),
    )
    assert any("from <version> through <version>" in p for p in guard.scan_texts())


def test_missing_watched_file_is_reported(monkeypatch, tmp_path: Path) -> None:
    _docs(monkeypatch, tmp_path, {}, scanned=())
    monkeypatch.setattr(guard, "WATCHED_DOCS", ("CHANGELOG.md",))
    assert any("is missing" in problem for problem in guard.scan_texts())


# --------------------------------------------------------------------------- #
# npm first-attested claim
# --------------------------------------------------------------------------- #


def _npm_first_doc(version: str) -> str:
    return (
        f"`{version}` is the first npm version with a Sigstore attestation.\n"
        "\nPyPI: every file of every PyPI release from `5.1.0` through `5.5.1` carries a "
        "PEP 740 provenance attestation.\n"
    )


def test_matching_npm_first_claim_is_clean(monkeypatch, tmp_path: Path) -> None:
    _docs(monkeypatch, tmp_path, {"README.md": _npm_first_doc("5.4.5")})
    _registry(monkeypatch)
    problems, _notes = guard.scan_live()
    assert problems == [], problems


def test_stale_npm_first_version_is_rejected(monkeypatch, tmp_path: Path) -> None:
    _docs(monkeypatch, tmp_path, {"README.md": _npm_first_doc("5.4.6")})
    _registry(monkeypatch)
    problems, _notes = guard.scan_live()
    assert any("earlier versions are attested" in problem for problem in problems), problems


def test_unattested_claimed_npm_version_is_rejected(monkeypatch, tmp_path: Path) -> None:
    _docs(monkeypatch, tmp_path, {"README.md": _npm_first_doc("5.4.4")})
    _registry(monkeypatch)
    problems, _notes = guard.scan_live()
    assert any("does not return 200" in problem for problem in problems), problems


def test_later_unattested_npm_version_is_rejected(monkeypatch, tmp_path: Path) -> None:
    _docs(monkeypatch, tmp_path, {"README.md": _npm_first_doc("5.4.5")})
    _registry(monkeypatch, npm={**NPM_SNAPSHOT, "5.5.0": False})
    problems, _notes = guard.scan_live()
    assert any("but these are not" in problem for problem in problems), problems


# --------------------------------------------------------------------------- #
# Inconclusive and malformed registry answers must fail closed
# --------------------------------------------------------------------------- #


def test_inconclusive_status_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(guard, "PROBE_BACKOFF_SECONDS", 0.0)

    def rate_limited(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(guard.urllib.request, "urlopen", rate_limited)
    with pytest.raises(guard.ProbeError):
        guard.probe("https://example.invalid/x", attempts=2)


def test_unreachable_endpoint_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(guard, "PROBE_BACKOFF_SECONDS", 0.0)

    def unreachable(request, timeout=None):
        raise urllib.error.URLError("name resolution failed")

    monkeypatch.setattr(guard.urllib.request, "urlopen", unreachable)
    with pytest.raises(guard.ProbeError):
        guard.probe("https://example.invalid/x", attempts=2)


def test_inconclusive_probe_for_one_version_cannot_make_the_claim_pass(
    monkeypatch, tmp_path: Path
) -> None:
    """An inconclusive answer must never remove a version from the comparison."""
    _docs(monkeypatch, tmp_path, {"README.md": TRUE_RANGE_DOC})
    monkeypatch.setattr(
        guard,
        "_fetch_json",
        lambda url, **kwargs: {
            "releases": {
                "5.1.0": [{"filename": "a.whl"}],
                "5.5.0": [{"filename": "b.whl"}],
            }
        },
    )

    def flaky(url, timeout=20.0, attempts=guard.PROBE_ATTEMPTS):
        if "5.5.0" in url:
            raise guard.ProbeError(f"{url}: HTTP 429")
        return 200

    monkeypatch.setattr(guard, "probe", flaky)
    monkeypatch.setattr(guard, "measure_npm", lambda: dict(NPM_SNAPSHOT))
    problems, _notes = guard.scan_live()
    assert any("could not be measured" in problem for problem in problems), problems


def test_malformed_json_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(guard, "PROBE_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(
        guard.urllib.request, "urlopen", lambda request, timeout=None: _Response(b"<html>")
    )
    with pytest.raises(guard.ProbeError):
        guard._fetch_json("https://example.invalid/json", attempts=2)


def test_http_error_on_the_registry_document_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(guard, "PROBE_BACKOFF_SECONDS", 0.0)

    def server_error(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 500, "Server Error", {}, None)

    monkeypatch.setattr(guard.urllib.request, "urlopen", server_error)
    with pytest.raises(guard.ProbeError):
        guard._fetch_json("https://example.invalid/json", attempts=2)


def test_registry_answer_without_releases_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(guard, "_fetch_json", lambda url, **kwargs: {"info": {}})
    with pytest.raises(guard.ProbeError):
        guard.measure_pypi()


def test_version_without_files_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(guard, "_fetch_json", lambda url, **kwargs: {"releases": {"5.5.1": []}})
    with pytest.raises(guard.ProbeError):
        guard.measure_pypi()


def test_malformed_file_entry_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(
        guard,
        "_fetch_json",
        lambda url, **kwargs: {"releases": {"5.5.1": [{"nope": 1}]}},
    )
    with pytest.raises(guard.ProbeError):
        guard.measure_pypi()


def test_unparsable_npm_version_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(guard, "_fetch_json", lambda url, **kwargs: {"versions": {"5.6.0-rc1": {}}})
    with pytest.raises(guard.ProbeError):
        guard.measure_npm()


def test_unmeasurable_registry_makes_the_run_fail(monkeypatch, tmp_path: Path) -> None:
    _docs(monkeypatch, tmp_path, {"README.md": TRUE_RANGE_DOC})

    def unreachable() -> dict[str, bool]:
        raise guard.ProbeError("unreachable")

    monkeypatch.setattr(guard, "measure_pypi", unreachable)
    monkeypatch.setattr(guard, "measure_npm", unreachable)
    problems, _notes = guard.scan_live()
    assert len(problems) == 2, problems
    assert all("could not be measured" in problem for problem in problems), problems


# --------------------------------------------------------------------------- #
# The negative statement
# --------------------------------------------------------------------------- #


def test_missing_negative_statement_is_rejected(monkeypatch, tmp_path: Path) -> None:
    _docs(
        monkeypatch,
        tmp_path,
        {"README.md": TRUE_RANGE_DOC},
        negative=("README.md",),
    )
    problems = guard.scan_texts()
    assert any("carry no" in problem for problem in problems), problems


def test_present_negative_statement_is_accepted(monkeypatch, tmp_path: Path) -> None:
    _docs(
        monkeypatch,
        tmp_path,
        {
            "README.md": TRUE_RANGE_DOC
            + "\nEvery earlier PyPI release has no attestation and returns `404`.\n"
        },
        negative=("README.md",),
    )
    assert guard.scan_texts() == []


def test_stale_negative_statement_is_rejected(monkeypatch, tmp_path: Path) -> None:
    """The docs must not claim releases are unattested when none are."""
    _docs(
        monkeypatch,
        tmp_path,
        {
            "README.md": (
                "Every file of every PyPI release from `5.1.0` through `5.5.1` carries a "
                "PEP 740 provenance attestation, and no release has no attestation.\n"
            )
        },
        negative=("README.md",),
    )
    _registry(monkeypatch)
    problems, _notes = guard.scan_live()
    assert any("statement is stale" in problem for problem in problems), problems


def test_true_negative_statement_survives_the_live_check(monkeypatch, tmp_path: Path) -> None:
    _docs(
        monkeypatch,
        tmp_path,
        {
            "README.md": TRUE_RANGE_DOC
            + "\nPyPI releases `4.0.0` and `5.0.0` have no attestation.\n"
        },
        negative=("README.md",),
    )
    _registry(monkeypatch)
    problems, _notes = guard.scan_live()
    assert problems == [], problems


# --------------------------------------------------------------------------- #
# CLI plumbing
# --------------------------------------------------------------------------- #


def test_offline_mode_never_probes(monkeypatch) -> None:
    def explode() -> None:
        raise AssertionError("the live probe must not run in --offline mode")

    monkeypatch.setattr(guard, "measure_pypi", explode)
    monkeypatch.setattr(guard, "measure_npm", explode)
    assert guard.main(["--offline"]) == 0


def test_main_reports_problems_as_exit_code_one(monkeypatch) -> None:
    monkeypatch.setattr(guard, "scan_texts", lambda: ["synthetic problem"])
    assert guard.main(["--offline"]) == 1


@pytest.mark.parametrize(
    ("version", "key"),
    [("5.1.0", (5, 1, 0)), ("5.10.0", (5, 10, 0))],
)
def test_version_key_orders_numerically(version: str, key: tuple[int, ...]) -> None:
    assert guard._version_key(version) == key
