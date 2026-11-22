"""Check current report measurements against the latest benchmark outputs.

This checks ``report/current_results.md``. The long-form ``report.md`` is a
historical archive and is intentionally not checked against the latest run.

Usage::

    python -m report.check_numbers          # report mismatches, exit 1
    python -m report.check_numbers --list   # show every registered claim

Each registered expression captures the numbers printed in the report and
compares them with ``summary.json`` and ``tests.json``.  There are two kinds of
number and they are held to different standards:

* **counts** (posts, cases, edges, iterations, tests) must match *exactly*;
* **measurements** (times, speedups, recall, NMI, inertia) may differ only by the
  rounding of the digits that were printed -- half a unit in the last printed
  place -- so ``0.1040`` cannot stand in for an ARI of ``0.0949``.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = os.path.join(ROOT, "report", "tables")

#: A number the report should print: ``(value, kind)`` with kind ``"int"`` or ``"float"``.
Expected = Tuple[float, str]


def load_json(name: str) -> Dict[str, object]:
    """Read one JSON file from ``report/tables``.

    Args:
        name: File name, ``summary.json`` or ``tests.json``.

    Returns:
        The parsed mapping.

    Complexity: Time O(size of file); space O(size of file).
    """
    with open(os.path.join(TABLES, name), "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_summary() -> Dict[str, object]:
    """Read ``report/tables/summary.json``.

    Returns:
        The parsed mapping.

    Complexity: Time O(size of file); space O(size of file).
    """
    return load_json("summary.json")


def read(path: str) -> str:
    """Read a project file.

    Args:
        path: Path relative to the project root.

    Returns:
        The text.

    Complexity: Time O(size of file); space O(size of file).
    """
    with open(os.path.join(ROOT, path), "r", encoding="utf-8") as handle:
        return handle.read()


#: Registered claims: ``(file, regex, label)``. Each capture group is checked.
CLAIMS: List[Tuple[str, str, str]] = [
    ("report/current_results.md", r"\| 20 Newsgroups \| `20news-single-split` \| ([\d,]+) posts", "news documents"),
    ("report/current_results.md", r"\| Legal Case Reports \| `legal-case-reports` \| ([\d,]+) cases", "legal cases"),
    ("report/current_results.md", r"\| Legal Case Reports[^|]+\|[^|]+\| [\d,]+ cases \| ([\d,]+) citation records; ([\d,]+) resolved graph edges", "legal edge counts"),
    ("report/current_results.md", r"\| Indexed BM25 vs\. pre-tokenised scan[^|]+\| ([\d,\.]+) ms vs\. ([\d,\.]+) ms \(\*\*([\d,\.]+)×\*\*\)", "scalability"),
    ("report/current_results.md", r"\| K-Means pruning, probe 1 \| ([\d\.]+)× speedup; \*\*([\d\.]+)% Recall@10", "probe 1"),
    ("report/current_results.md", r"\| K-Means pruning, probe 2 \| ([\d\.]+)× speedup; \*\*([\d\.]+)% Recall@10", "probe 2"),
    ("report/current_results.md", r"\| K-Means pruning, probe 3 \| ([\d\.]+)× speedup; \*\*([\d\.]+)% Recall@10", "probe 3"),
    ("report/current_results.md", r"purity \*\*([\d\.]+)\*\*, NMI \*\*([\d\.]+)\*\*, and ARI \*\*([\d\.]+)\*\*", "kmeans metrics"),
    ("report/current_results.md", r"K-Means ran ([\d,]+) iterations with inertia \*\*([\d,\.]+)\*\*", "kmeans build"),
    ("report/current_results.md", r"\| Citation graph \| ([\d,]+) nodes; ([\d,]+) edges \|", "citation graph"),
    ("report/current_results.md", r"The full test suite passed: \*\*([\d,]+) tests\*\*", "test count"),
]


def expected() -> Dict[str, List[Expected]]:
    """Compute the values the registered claims should hold.

    Returns:
        Label -> list of ``(value, kind)`` in capture order.

    Complexity: Time O(1) beyond loading files; space O(claims).
    """
    summary = load_summary()
    tests = load_json("tests.json")
    graph = summary["graph"]
    kmeans = summary["kmeans"]
    metrics = kmeans["metrics"]
    scalability = summary["scalability"]
    query_time = summary["query_time"]["probe"]
    last = len(scalability["sizes"]) - 1
    custom_ms = float(scalability["custom_mean_ms"][last])
    naive_ms = float(scalability["naive_mean_ms"][last])

    def count(value: object) -> Expected:
        return (float(value), "int")

    def measure(value: object) -> Expected:
        return (float(value), "float")

    def probe(setting: str) -> List[Expected]:
        entry = query_time[setting]
        return [measure(entry["speedup"]), measure(float(entry["recall"]) * 100.0)]

    return {
        "news documents": [count(metrics["n"])],
        "legal cases": [count(graph["nodes"])],
        "legal edge counts": [count(graph["citation_records"]), count(graph["edges"])],
        "scalability": [
            measure(custom_ms),
            measure(naive_ms),
            measure(naive_ms / max(1e-9, custom_ms)),
        ],
        "probe 1": probe("1"),
        "probe 2": probe("2"),
        "probe 3": probe("3"),
        "kmeans metrics": [measure(metrics["purity"]), measure(metrics["nmi"]), measure(metrics["ari"])],
        "kmeans build": [count(kmeans["iterations"]), measure(kmeans["inertia"])],
        "citation graph": [count(graph["nodes"]), count(graph["edges"])],
        "test count": [count(tests["total"])],
    }


def _to_float(text: str) -> float:
    """Parse a printed number, tolerating thousands separators.

    Args:
        text: The captured text.

    Returns:
        The float value.

    Complexity: Time O(len(text)); space O(1).
    """
    return float(text.replace(",", ""))


def agrees(printed: str, want: float, kind: str) -> bool:
    """Whether a printed number is an acceptable rendering of the measured value.

    Args:
        printed: The number as the report prints it, for example ``"3,077"`` or
            ``"0.0949"``.
        want: The value from the benchmark output.
        kind: ``"int"`` for a count, which must match exactly and carry no
            decimal point, or ``"float"`` for a measurement.

    Returns:
        ``True`` for an exact count, or for a measurement within half a unit of
        the last printed digit (the most that rounding can explain).

    Complexity: Time O(len(printed)); space O(1).
    """
    got = _to_float(printed)
    if kind == "int":
        return "." not in printed and got == want
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    return abs(got - want) <= 0.5 * 10 ** (-decimals) + 1e-9


def check() -> List[str]:
    """Compare every registered claim with the run.

    Returns:
        Human-readable mismatch descriptions.

    Complexity: Time O(claims x file size); space O(mismatches).
    """
    wanted = expected()
    problems: List[str] = []
    cache: Dict[str, str] = {}
    for path, pattern, label in CLAIMS:
        if path not in cache:
            cache[path] = read(path)
        match = re.search(pattern, cache[path])
        if match is None:
            problems.append(f"{path}: claim {label!r} not found (pattern changed?)")
            continue
        printed = [group for group in match.groups() if group and re.fullmatch(r"[\d,\.]+", group)]
        if len(printed) != len(wanted[label]):
            problems.append(
                f"{path}: claim {label!r} printed {len(printed)} numbers, "
                f"expected {len(wanted[label])}"
            )
            continue
        for text, (want, kind) in zip(printed, wanted[label]):
            if not agrees(text, want, kind):
                problems.append(
                    f"{path}: {label} says {text} but the run produced {want:.6g} ({kind})"
                )
    tests = load_json("tests.json")
    if int(tests.get("failed", 0)) != 0:
        problems.append(f"tests.json records {tests['failed']} failed test(s)")
    return problems


def main(argv: Optional[List[str]] = None) -> int:
    """Run the check.

    Args:
        argv: Arguments (``--list`` prints the registry).

    Returns:
        Exit code: 0 when every claim matches.

    Complexity: Time O(claims); space O(problems).
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if "--list" in args:
        for path, _pattern, label in CLAIMS:
            print(f"{label:44s} {path}")
        return 0
    problems = check()
    if problems:
        print(f"[numbers] {len(problems)} mismatch(es):")
        for problem in problems:
            print("  " + problem)
        return 1
    print(f"[numbers] {len(CLAIMS)} registered claims agree with the committed run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
