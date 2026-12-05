"""Guard the documentation's provenance claims against the live registries.

Why this exists
---------------
This guard was written when **neither** registry served a provenance
attestation for any published release, so its job was to reject any affirmative
"attested" wording. That premise is no longer true: PyPI has served PEP 740
attestations since ``5.1.0`` and npm has served Sigstore attestations since
``5.4.5``. The guard therefore now does the opposite and equally necessary job:
it binds every affirmative claim in the docs to a live probe, so the docs can
neither over-claim nor silently go stale when a new release lands.

Two failure modes are guarded, in both directions:

1. **False affirmative.** A doc claims an attestation exists for a version (or
   a version range) that the registry does not actually attest. Rejected by
   probing the per-file PyPI ``/provenance`` endpoint and the npm attestations
   endpoint, and by requiring every version named in an affirmative sentence to
   be attested.
2. **Stale range or stale negative.** A new release is published, but the docs
   still describe the old attested range as if it were current; or the docs
   still say some releases are unattested when none are. Rejected because the
   documented range must equal the measured range and the documented negative
   must still be true.

The guard **fails closed**. Unverifiable is not the same as safe: an endpoint
that cannot be reached, that answers with a status other than ``200``/``404``,
that returns malformed JSON, or that is missing the fields this guard needs is a
failure, never a pass. Dropping such a version from the comparison would let an
inconclusive answer silently remove a version from the range check, which is
exactly how a false claim survives. Every probe is therefore retried a few times
and then raised as a problem.

Usage
-----
    python tools/check_provenance_claims.py                    # text + live probe + snapshot
    python tools/check_provenance_claims.py --verify-snapshot  # the same, stated explicitly
    python tools/check_provenance_claims.py --offline          # text only, no verification

Exit codes: 0 clean, 1 a claim problem was found. ``--offline`` is an explicit
opt-out that verifies nothing; CI always runs the full check.

Every run that probes the registries also re-measures them and compares the
answer with ``PYPI_SNAPSHOT``/``NPM_SNAPSHOT`` below, the frozen state the
guard's own test suite is pinned to. Those tests stay offline by substituting
the snapshot for the live probes, which is only sound while the snapshot still
equals reality, so the comparison belongs to CI rather than to pytest. It is
on by default and not a flag anyone has to remember: ``--offline`` is the only
way to skip it, and ``--offline`` verifies nothing at all. The
``provenance-claims`` job in ``.github/workflows/tests.yml`` runs this guard on
every push to main and every pull request.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]

# Documentation this guard polices.
#
# CHANGELOG.md is listed for existence checking but deliberately excluded from
# the affirmative scan: it is a historical record written in the past tense, so
# it necessarily *describes* claims that were once wrong. Scanning it would flag
# the very corrections this guard exists to encourage. Current-state truth lives
# in the files below.
SCANNED_DOCS = (
    "README.md",
    "SECURITY.md",
    "docs/npm.md",
    "docs/supply-chain.md",
    "docs/release.md",
)

WATCHED_DOCS = SCANNED_DOCS + ("CHANGELOG.md",)

PACKAGE = "scientific-computing-system-2.0"

PYPI_JSON_URL = f"https://pypi.org/pypi/{PACKAGE}/json"
PYPI_PROVENANCE_URL = "https://pypi.org/integrity/{package}/{version}/{filename}/provenance"
NPM_REGISTRY_URL = f"https://registry.npmjs.org/{PACKAGE}"
NPM_ATTESTATION_URL = "https://registry.npmjs.org/-/npm/v1/attestations/{package}@{version}"

# The frozen registry state the guard's own test suite is pinned to.
#
# ``tests/test_provenance_guard.py`` substitutes these two mappings for the live
# probes so the unit suite stays hermetic and offline. A frozen snapshot is only
# worth something while it still equals reality, so every run that probes the
# registries re-measures them and fails the moment they disagree with what is
# recorded here: a new release, a published file that lost its attestation or an
# npm version that gained one all fail and name the versions that moved.
# Measured live on 2026-12-04 and re-measured live the same day with identical
# results, then re-measured in full on 2026-12-05 after `5.5.2` published.
# Refresh both mappings when a release lands.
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
    "5.5.2": True,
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
    "5.5.2": True,
}

# These files must state the current attested state, not merely mention it.
REQUIRED_CLAIM_FILES = ("README.md", "SECURITY.md", "docs/supply-chain.md", "docs/npm.md")

# These files must also state the negative: that some published releases carry
# no attestation. Without that statement the docs read as "everything is
# attested", which is false for the releases that predate the trusted publisher.
REQUIRED_NEGATIVE_FILES = ("README.md", "SECURITY.md", "docs/supply-chain.md")

VERSION_RE = re.compile(r"\b\d+\.\d+\.\d+\b")

# Only these two statuses are conclusive answers to "does an attestation exist".
CONCLUSIVE_STATUSES = (200, 404)

# An inconclusive answer is retried, then failed closed.
PROBE_ATTEMPTS = 3
PROBE_BACKOFF_SECONDS = 1.5
MAX_WORKERS = 8


class ProbeError(RuntimeError):
    """A registry answer that cannot be trusted to verify or refute a claim."""


class AffirmativeClaim(NamedTuple):
    """One non-negated attestation assertion found in the documentation."""

    doc: str
    line: int
    offset: int
    registry: str  # "pypi", "npm" or "both"
    versions: tuple[str, ...]
    snippet: str


class RangeClaim(NamedTuple):
    """A documented "from X through Y" attested range."""

    doc: str
    line: int
    registry: str
    low: str
    high: str


class FirstClaim(NamedTuple):
    """A documented "X is the first npm version with a Sigstore attestation"."""

    doc: str
    line: int
    version: str


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


# Phrases that assert or imply a published artifact carries provenance. Each
# must be negated in context ("no attestation", "not attested", "cannot mint")
# or bound to a version so the live probe can check it. The guard matches the
# affirmative form only.
FORBIDDEN_AFFIRMATIVE = (
    r"(?<!no )(?<!not )\bis attested\b",
    r"(?<!no )(?<!not )\bare attested\b",
    r"(?<!no )(?<!not )\bwas attested\b",
    r"(?<!no )(?<!not )\bprovenance[- ]attested\b",
    r"(?<!no )(?<!not )\bsigned provenance\b",
    r"(?<!no )(?<!not )\bwith provenance\b",
    r"(?<!no )(?<!not )\bcarries an attestation\b",
    r"(?<!no )(?<!not )\bcarries a Sigstore attestation\b",
    r"(?<!no )(?<!not )\bcarries a PEP 740 provenance attestation\b",
    r"(?<!no )(?<!not )\bverified provenance\b",
    r"\bPEP 740 attestation (?:is|was) (?:present|available)\b",
)

# A documented attested range: "from X through Y". The registry it belongs to is
# decided from context, because the docs use the same wording for PyPI and npm.
RANGE_RE = re.compile(r"from\s+`?(\d+\.\d+\.\d+)`?\s+through\s+`?(\d+\.\d+\.\d+)`?")

# The documented npm claim is a starting version: "<v> is the first npm version
# with a Sigstore attestation".
NPM_FIRST_RE = re.compile(
    r"`?(\d+\.\d+\.\d+)`?[^.]{0,120}?is the\s+first npm version with a Sigstore attestation",
    re.DOTALL,
)

# A statement that some published artifact carries no attestation. Checked
# against the raw document: the negation frequently sits next to an inline-code
# span (``has no `attestations` field``), which the masked copy blanks out.
NEGATED_ATTESTATION = re.compile(
    r"(?:no|not|never|without|cannot|can't|absent|missing)\b[^.]{0,120}?"
    r"\b(?:attestations?|attested|provenance)\b",
    re.IGNORECASE,
)

PYPI_HINT = re.compile(r"\bpypi\b", re.IGNORECASE)
NPM_HINT = re.compile(r"\bnpm\b", re.IGNORECASE)

# A sentence ends at . ! or ? followed by optional markdown emphasis markers and
# whitespace. The trailing-whitespace requirement keeps "5.4.5" and "pypi.org"
# from being split in half.
SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])[*_`)\]]*\s+")


def _negated_context(text: str, match: re.Match[str]) -> bool:
    """True when a preceding negation governs the match.

    Looks back over the same sentence for a negator, so "no attestation" and
    "do not treat it as an attested build" are not flagged while "is attested"
    on its own is. ``text`` must be the *unmasked* document: a negator such as
    ``returns `404``` lives inside an inline-code span, which the masked copy
    blanks out.
    """
    start = text.rfind(".", 0, match.start()) + 1
    window = text[start : match.start()].lower()
    return any(
        token in window
        for token in (
            "no ",
            "not ",
            "never",
            "without",
            "cannot",
            "can't",
            "do not",
            "doesn't",
            "absent",
            "returns `404`",
            "pending",
        )
    )


# A quoted span is a citation, not the document's own assertion. CHANGELOG.md has
# to be able to quote the phrases this guard forbids (that is how a regression
# gets described), so inline code and quoted text are blanked before scanning.
QUOTED_SPANS = (
    re.compile(r"`[^`]*`"),
    re.compile(r"\"[^\"\n]{0,120}\""),
    re.compile(r"'[^'\n]{0,120}'"),
)


def _mask_quoted(text: str) -> str:
    """Replace quoted spans with spaces, preserving offsets and line numbers."""
    masked = text
    for pattern in QUOTED_SPANS:
        masked = pattern.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def _paragraph_bounds(text: str, offset: int) -> tuple[int, int]:
    """Bounds of the blank-line-delimited paragraph containing ``offset``."""
    start = text.rfind("\n\n", 0, offset) + 2
    end = text.find("\n\n", offset)
    return start, (len(text) if end == -1 else end)


def _paragraph_of(text: str, offset: int) -> str:
    """Return the blank-line-delimited paragraph containing ``offset``."""
    start, end = _paragraph_bounds(text, offset)
    return text[start:end]


def _sentence_of(text: str, offset: int) -> str:
    """Return the sentence containing ``offset``, without breaking on versions."""
    block_start, block_end = _paragraph_bounds(text, offset)
    start, end = block_start, block_end
    for match in SENTENCE_BREAK_RE.finditer(text, block_start, block_end):
        if match.start() < offset:
            start = match.end()
        else:
            end = match.start()
            break
    return text[start:end]


def _registry_for(text: str, offset: int, *, sentence_wins: bool) -> str:
    """Which registry a claim at ``offset`` is about.

    For an affirmative sentence the sentence itself wins when it names a
    registry, because "PyPI releases are attested; npm from 5.4.5 is too"
    asserts something about both. For a documented range the registry is the one
    the range is attached to, so the nearest mention before it decides. When
    nothing says which registry is meant, the claim is checked against **both**,
    so an ambiguous sentence cannot slip through.
    """
    if sentence_wins:
        sentence = _sentence_of(text, offset)
        named = {
            name for name, hint in (("pypi", PYPI_HINT), ("npm", NPM_HINT)) if hint.search(sentence)
        }
        if len(named) == 2:
            return "both"
        if len(named) == 1:
            return named.pop()

    block_start, block_end = _paragraph_bounds(text, offset)
    for window, nearest in ((text[block_start:offset], max), (text[offset:block_end], min)):
        hits = [
            (match.start(), name)
            for name, hint in (("pypi", PYPI_HINT), ("npm", NPM_HINT))
            for match in hint.finditer(window)
        ]
        if hits:
            return nearest(hits)[1]
    return "both"


def _snippet(raw: str, match: re.Match[str]) -> str:
    return raw[max(0, match.start() - 40) : match.end() + 40].replace("\n", " ")


def affirmative_claims() -> list[AffirmativeClaim]:
    """Every non-negated attestation assertion in the scanned documentation.

    Nothing is skipped here: a version in the paragraph is *not* a licence to
    ignore the sentence. Each claim carries the versions named in its own
    sentence so the live probe can check every one of them.
    """
    claims: list[AffirmativeClaim] = []
    for rel in SCANNED_DOCS:
        path = ROOT / rel
        if not path.exists():
            continue
        raw = path.read_text(encoding="utf-8")
        masked = _mask_quoted(raw)
        seen: set[tuple[int, int]] = set()
        for pattern in FORBIDDEN_AFFIRMATIVE:
            for match in re.finditer(pattern, masked, re.IGNORECASE):
                if _negated_context(raw, match):
                    continue
                span = (match.start(), match.end())
                if span in seen:
                    continue
                seen.add(span)
                sentence = _sentence_of(raw, match.start())
                claims.append(
                    AffirmativeClaim(
                        doc=rel,
                        line=raw[: match.start()].count("\n") + 1,
                        offset=match.start(),
                        registry=_registry_for(raw, match.start(), sentence_wins=True),
                        versions=tuple(VERSION_RE.findall(sentence)),
                        snippet=_snippet(raw, match),
                    )
                )
    return claims


def documented_claims() -> tuple[list[RangeClaim], list[FirstClaim]]:
    """Extract **every** documented range and first-attested npm version.

    Every match is returned: a file may state more than one range, and verifying
    only the first one would let a later, stale or false range pass unchecked.
    """
    ranges: list[RangeClaim] = []
    firsts: list[FirstClaim] = []
    for rel in SCANNED_DOCS:
        path = ROOT / rel
        if not path.exists():
            continue
        raw = path.read_text(encoding="utf-8")
        for match in RANGE_RE.finditer(raw):
            ranges.append(
                RangeClaim(
                    doc=rel,
                    line=raw[: match.start()].count("\n") + 1,
                    registry=_registry_for(raw, match.start(), sentence_wins=False),
                    low=match.group(1),
                    high=match.group(2),
                )
            )
        for match in NPM_FIRST_RE.finditer(raw):
            firsts.append(
                FirstClaim(
                    doc=rel,
                    line=raw[: match.start()].count("\n") + 1,
                    version=match.group(1),
                )
            )
    return ranges, firsts


def scan_texts() -> list[str]:
    """Return one problem string per unverifiable or missing provenance claim."""
    problems: list[str] = []
    for rel in WATCHED_DOCS:
        if not (ROOT / rel).exists():
            problems.append(f"{rel}: file listed in the guard is missing")

    ranges, firsts = documented_claims()
    for claim in affirmative_claims():
        if claim.versions:
            # Bound to the versions it names: the live probe checks each one.
            continue
        raw = (ROOT / claim.doc).read_text(encoding="utf-8")
        paragraph = _paragraph_of(raw, claim.offset)
        if RANGE_RE.search(paragraph) or NPM_FIRST_RE.search(paragraph):
            # Bound to a documented range in the same paragraph; every range is
            # verified live.
            continue
        problems.append(
            f"{claim.doc}:{claim.line}: blanket provenance claim that names no version "
            f"and is not bound to a documented range, so it cannot be checked "
            f"-> ...{claim.snippet}..."
        )

    for rel in REQUIRED_CLAIM_FILES:
        path = ROOT / rel
        if not path.exists():
            problems.append(f"{rel}: required provenance statement is missing")
            continue
        raw = path.read_text(encoding="utf-8")
        if "attestation" not in raw.lower() and "attested" not in raw.lower():
            problems.append(f"{rel}: must discuss whether an attestation exists")
        if not any(r.doc == rel and r.registry in ("pypi", "both") for r in ranges):
            problems.append(
                f"{rel}: must state the attested PyPI range as 'from <version> "
                "through <version>' so it can be checked"
            )

    for rel in REQUIRED_NEGATIVE_FILES:
        path = ROOT / rel
        if not path.exists():
            problems.append(f"{rel}: required statement of the negative is missing")
            continue
        raw = path.read_text(encoding="utf-8")
        if "attestation" not in raw.lower() and "attested" not in raw.lower():
            problems.append(f"{rel}: must discuss whether an attestation exists")
        if not NEGATED_ATTESTATION.search(raw):
            problems.append(
                f"{rel}: must state plainly that some published releases carry no "
                "attestation, so the docs do not read as 'everything is attested'"
            )
    return problems


def probe(url: str, timeout: float = 20.0, attempts: int = PROBE_ATTEMPTS) -> int:
    """Return the conclusive HTTP status for ``url``.

    Raises :class:`ProbeError` when no conclusive answer can be obtained, so an
    unreachable or rate-limited endpoint can never make a claim pass.
    """
    request = urllib.request.Request(url, headers={"user-agent": "provenance-claim-guard"})
    last: object = "no attempt was made"
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                return int(response.status)
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            if status in CONCLUSIVE_STATUSES:
                return status
            last = f"HTTP {status}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < attempts:
            time.sleep(PROBE_BACKOFF_SECONDS * (attempt + 1))
    raise ProbeError(f"{url}: no conclusive answer after {attempts} attempts ({last})")


def _fetch_json(url: str, timeout: float = 30.0, attempts: int = PROBE_ATTEMPTS) -> dict:
    """Fetch and parse ``url`` as a JSON object, or raise :class:`ProbeError`.

    A malformed body, an HTTP error or an unreachable host is a failure, never a
    silently empty answer.
    """
    request = urllib.request.Request(url, headers={"user-agent": "provenance-claim-guard"})
    last: object = "no attempt was made"
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            last = f"HTTP {int(exc.code)}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        else:
            try:
                payload = json.loads(body)
            except ValueError as exc:
                last = f"malformed JSON: {exc}"
            else:
                if not isinstance(payload, dict):
                    raise ProbeError(f"{url}: expected a JSON object, got {type(payload).__name__}")
                return payload
        if attempt + 1 < attempts:
            time.sleep(PROBE_BACKOFF_SECONDS * (attempt + 1))
    raise ProbeError(f"{url}: unusable answer after {attempts} attempts ({last})")


def _sorted_versions(versions: object, source: str) -> list[str]:
    """Sort published versions numerically, failing closed on anything unparsable."""
    if not isinstance(versions, dict) or not versions:
        raise ProbeError(f"{source}: answer carries no usable version mapping")
    try:
        return sorted(versions, key=_version_key)
    except (TypeError, ValueError) as exc:
        raise ProbeError(f"{source}: unparsable version in the registry answer ({exc})") from exc


def measure_pypi() -> dict[str, bool]:
    """Probe every published PyPI file's per-file provenance endpoint.

    Returns a mapping of version to "every published file answered ``200``". A
    version with an inconclusive answer, a malformed file entry or no files at
    all raises :class:`ProbeError`: it cannot be allowed to pass as verified.
    """
    data = _fetch_json(PYPI_JSON_URL)
    releases = data.get("releases")
    if not isinstance(releases, dict) or not releases:
        raise ProbeError(f"{PYPI_JSON_URL}: answer carries no usable 'releases' mapping")

    targets: list[tuple[str, str]] = []
    for version, files in releases.items():
        if not isinstance(files, list) or not files:
            raise ProbeError(
                f"pypi {version}: no published file to probe, so it cannot be verified"
            )
        for entry in files:
            if not isinstance(entry, dict) or not isinstance(entry.get("filename"), str):
                raise ProbeError(f"pypi {version}: malformed file entry in the registry answer")
            targets.append(
                (
                    version,
                    PYPI_PROVENANCE_URL.format(
                        package=PACKAGE, version=version, filename=entry["filename"]
                    ),
                )
            )

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        statuses = list(pool.map(lambda item: probe(item[1]), targets))

    per_version: dict[str, list[int]] = {}
    for (version, _url), status in zip(targets, statuses, strict=True):
        per_version.setdefault(version, []).append(status)
    return {version: all(status == 200 for status in seen) for version, seen in per_version.items()}


def measure_npm() -> dict[str, bool]:
    """Probe the attestations endpoint of every published npm version."""
    data = _fetch_json(NPM_REGISTRY_URL)
    versions = _sorted_versions(data.get("versions"), NPM_REGISTRY_URL)
    urls = [NPM_ATTESTATION_URL.format(package=PACKAGE, version=version) for version in versions]
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        statuses = list(pool.map(probe, urls))
    return {version: status == 200 for version, status in zip(versions, statuses, strict=True)}


def _check_attested(
    doc: str, line: int, registry: str, version: str, measured: dict[str, bool]
) -> list[str]:
    if version not in measured:
        return [
            f"{doc}:{line}: asserts an attestation for {registry} {version}, but the "
            "registry does not publish that version"
        ]
    if not measured[version]:
        return [
            f"{doc}:{line}: asserts an attestation for {registry} {version}, but the "
            f"live {registry} probe does not confirm one"
        ]
    return []


def _check_range(claim: RangeClaim, registry: str, measured: dict[str, bool]) -> list[str]:
    low, high = _version_key(claim.low), _version_key(claim.high)
    problems: list[str] = []
    if low > high:
        return [
            f"{claim.doc}:{claim.line}: documents an inverted {registry} range "
            f"{claim.low}..{claim.high}"
        ]
    inside_unattested = sorted(
        version
        for version, attested in measured.items()
        if not attested and low <= _version_key(version) <= high
    )
    if inside_unattested:
        problems.append(
            f"{claim.doc}:{claim.line}: claims every {registry} version in "
            f"{claim.low}..{claim.high} is attested, but these are not: {inside_unattested}"
        )
    outside_attested = sorted(
        version
        for version, attested in measured.items()
        if attested and not low <= _version_key(version) <= high
    )
    if outside_attested:
        problems.append(
            f"{claim.doc}:{claim.line}: documents the attested {registry} range as "
            f"{claim.low}..{claim.high}, but these attested versions fall outside it: "
            f"{outside_attested}"
        )
    return problems


def _check_first(claim: FirstClaim, measured: dict[str, bool]) -> list[str]:
    key = _version_key(claim.version)
    problems: list[str] = []
    if claim.version not in measured:
        problems.append(
            f"{claim.doc}:{claim.line}: documents {claim.version} as the first attested "
            "npm version, but npm does not publish that version"
        )
    elif not measured[claim.version]:
        problems.append(
            f"{claim.doc}:{claim.line}: documents {claim.version} as the first attested "
            "npm version, but that version's attestations endpoint does not return 200"
        )
    earlier_attested = sorted(
        version
        for version, attested in measured.items()
        if attested and _version_key(version) < key
    )
    if earlier_attested:
        problems.append(
            f"{claim.doc}:{claim.line}: documents {claim.version} as the first attested "
            f"npm version, but these earlier versions are attested: {earlier_attested}"
        )
    later_unattested = sorted(
        version
        for version, attested in measured.items()
        if not attested and _version_key(version) > key
    )
    if later_unattested:
        problems.append(
            f"{claim.doc}:{claim.line}: documents {claim.version} as the first attested "
            "npm version and implies later ones are attested, but these are not: "
            f"{later_unattested}"
        )
    return problems


def _measure(
    label: str, measure: Callable[[], dict[str, bool]], problems: list[str]
) -> dict[str, bool] | None:
    try:
        return measure()
    except ProbeError as exc:
        problems.append(
            f"{label} attestation state could not be measured, so no documented claim "
            f"can pass: {exc}"
        )
        return None


def scan_live() -> tuple[list[str], list[str]]:
    """Cross-check every documented claim against the live registries.

    Returns ``(problems, notes)``. Notes are confirmations only; they can never
    suppress a problem. Anything the registries cannot answer conclusively is a
    problem, because an inconclusive answer must not be able to make a claim
    pass.
    """
    problems, notes, _pypi, _npm = _scan_live()
    return problems, notes


def _scan_live() -> tuple[list[str], list[str], dict[str, bool] | None, dict[str, bool] | None]:
    """:func:`scan_live` plus the measurements it took.

    ``main`` needs the measurements to compare the frozen snapshot against them
    without probing the registries a second time: 425 PyPI files and 14 npm
    versions are already enough traffic for one run.
    """
    problems: list[str] = []
    notes: list[str] = []

    pypi = _measure("PyPI", measure_pypi, problems)
    npm = _measure("npm", measure_npm, problems)

    ranges, firsts = documented_claims()

    for claim in affirmative_claims():
        for version in claim.versions:
            for registry, measured in (("pypi", pypi), ("npm", npm)):
                if measured is None or claim.registry not in (registry, "both"):
                    continue
                problems.extend(_check_attested(claim.doc, claim.line, registry, version, measured))

    for claim in ranges:
        for registry, measured in (("pypi", pypi), ("npm", npm)):
            if measured is None or claim.registry not in (registry, "both"):
                continue
            found = _check_range(claim, registry, measured)
            if found:
                problems.extend(found)
            else:
                notes.append(
                    f"{claim.doc}:{claim.line}: {registry} range {claim.low}..{claim.high} "
                    "matches the live registry"
                )

    if npm is not None:
        for claim in firsts:
            problems.extend(_check_first(claim, npm))

    for rel in REQUIRED_NEGATIVE_FILES:
        path = ROOT / rel
        if not path.exists():
            continue
        if pypi is None and npm is None:
            continue
        raw = path.read_text(encoding="utf-8")
        verified: list[str] = []
        for version in sorted(set(VERSION_RE.findall(raw)), key=_version_key):
            for registry, measured in (("pypi", pypi), ("npm", npm)):
                if measured is not None and version in measured and not measured[version]:
                    verified.append(f"{registry} {version}")
        if not verified:
            problems.append(
                f"{rel}: states that some published releases carry no attestation, but "
                "every version it names is attested on both registries, so that "
                "statement is stale"
            )

    return problems, notes, pypi, npm


def _state_word(value: bool | None) -> str:
    """Describe a snapshot/registry answer, including "the version is gone"."""
    if value is None:
        return "not published"
    return "attested" if value else "unattested"


def _snapshot_drift(
    label: str, snapshot: dict[str, bool], measured: dict[str, bool] | None
) -> list[str]:
    """Every version whose recorded state differs from the live registry."""
    if measured is None:
        return [
            f"{label}: the frozen snapshot could not be compared, because the live "
            "registry could not be measured"
        ]
    problems: list[str] = []
    for version in sorted(set(snapshot) | set(measured), key=_version_key):
        recorded, actual = snapshot.get(version), measured.get(version)
        if recorded == actual:
            continue
        problems.append(
            f"{label} {version}: the frozen snapshot records {_state_word(recorded)}, but "
            f"the live registry answers {_state_word(actual)}"
        )
    return problems


def scan_snapshot(pypi: dict[str, bool] | None, npm: dict[str, bool] | None) -> list[str]:
    """Compare the frozen snapshot with what the registries just answered.

    ``None`` means the registry could not be measured, which is a failure here
    exactly as it is everywhere else in this guard: an inconclusive answer must
    never leave the snapshot looking verified.
    """
    return _snapshot_drift("PyPI", PYPI_SNAPSHOT, pypi) + _snapshot_drift("npm", NPM_SNAPSHOT, npm)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="skip the live registry probe (text checks only; verifies nothing)",
    )
    parser.add_argument(
        "--verify-snapshot",
        action="store_true",
        help="state the default explicitly: compare PYPI_SNAPSHOT/NPM_SNAPSHOT with the "
        "live registries (already done by every run that probes them)",
    )
    args = parser.parse_args(argv)

    problems = scan_texts()
    notes: list[str] = []

    if args.offline:
        notes.append("live probe skipped (--offline): no documented claim was verified")
        notes.append("the frozen registry snapshot was NOT compared (--offline)")
        if args.verify_snapshot:
            problems.append(
                "--verify-snapshot cannot run with --offline: the frozen snapshot can only "
                "be compared against registries that were actually measured"
            )
    else:
        live_problems, notes, pypi, npm = _scan_live()
        problems.extend(live_problems)
        problems.extend(scan_snapshot(pypi, npm))
        notes.append("the frozen registry snapshot was compared with the live registries")

    for note in notes:
        print(f"note: {note}")

    if problems:
        print(f"\n{len(problems)} provenance claim problem(s):", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    print("\nprovenance claims OK: every documented claim matches the live registries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
