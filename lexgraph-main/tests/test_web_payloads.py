"""Workbench payload helpers and page structure: measured evidence, three tabs."""

from __future__ import annotations

import os
import re

import web.server as web

SUMMARY = {
    "compare": {
        "hash": {
            "n": 1000, "insert_ms": 100.0, "dict_build_ms": 2.0, "lookup_ms": 50.0,
            "dict_lookup_ms": 1.0, "load_factor": 0.5,
        },
        "heap": {"n": 10, "k": 3, "custom_ms": 2.0, "heapq_ms": 1.0, "same_result": True},
        "bfs": {"custom_ms": 8.0, "custom_reached": 12, "networkx": {"ms": 0.5}},
        "kmeans": {
            "sample": 40, "custom_ms": 4000.0,
            "sklearn": {"ms": 1000.0},
        },
    },
    "kmeans": {"iterations": 7},
    "query_time": {"probe": {"1": {"speedup": 1.5, "recall": 0.5, "pool_fraction": 0.25}}},
}


def test_measured_notes_quote_the_recorded_numbers():
    live = {"bm25_ms": 1.25, "bm25_postings": 900.0, "probe_ms": 0.05,
            "bfs_ms": 3.0, "bfs_reached": 170.0}
    notes = web.measured_notes(SUMMARY, live)
    assert "1,000 inserts took 100 ms" in notes["HashTable.put"]
    assert "50x slower" in notes["HashTable.put"]
    assert "same result: yes" in notes["TopKHeap.push"]
    assert "1.25 ms" in notes["BM25.search"]
    assert "networkx 0.50 ms" in notes["BFS"] and "170 cases" in notes["BFS"]
    assert "4.0 s; sklearn 1.0 s" in notes["KMeans.fit"]
    assert "7 iterations" in notes["KMeans.fit"]
    assert "50% recall@10" in notes["agent cluster pruning"]


def test_measured_notes_never_invent_a_missing_measurement():
    assert web.measured_notes({}, {}) == {}


def test_load_summary_is_empty_without_a_run(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "TABLES_DIR", tmp_path)
    assert web.load_summary() == {}


def test_figures_payload_carries_the_real_summary():
    payload = web.figures_payload()
    assert payload["summary"] == web.load_summary()
    assert payload["figures"], "benchmark figures are served"


def test_page_has_exactly_the_three_requested_tabs():
    with open(os.path.join(web.WEB_DIR, "workbench.html"), encoding="utf-8") as handle:
        page = handle.read()
    tabs = re.findall(r'<button role="tab" id="tab-(\w+)"', page)
    assert tabs == ["search", "complexity", "results"]
    assert "view-tests" not in page and "loadTests" not in page
