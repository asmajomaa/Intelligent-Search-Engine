"""HTTP JSON API backing the LEXGRAPH-RAG workbench.

Standard library only (``http.server``): no Flask, no external dependency, so
``python main.py --serve`` works on a bare Python install.

Endpoints
---------
``GET  /``               the workbench page (``web/workbench.html``)
``GET  /api/info``       corpus, index and cluster metadata
``POST /api/query``      run one query through the agent
``GET  /api/complexity`` the measured complexity table (from the report data)
``GET  /api/tests``      the last pytest run's structured results
``GET  /api/figures``    the report's figure and table inventory
``POST /api/build``      rebuild the engine (long-running; needs ``X-Build-Token``)
``GET  /static/<file>``  report figures served for the Complexity/Results tabs

Every handler returns JSON with an ``error`` key on failure and an appropriate
status code, so the frontend can render failures instead of failing silently.

Security note: the server binds to ``127.0.0.1`` by default and rejects
requests whose ``Host`` header is not loopback, which blocks DNS-rebinding
attacks against a developer's browser.  Every POST also rejects a non-loopback
``Origin`` header, no CORS headers are ever sent (so browsers block cross-origin
reads and the preflight for the custom token header fails), and ``/api/build``
additionally requires the secret printed at startup (or ``$LEXGRAPH_BUILD_TOKEN``)
in an ``X-Build-Token`` header, compared in constant time.  It is a local development tool, not a
production service, and says so in the UI.
"""

from __future__ import annotations

import hmac
import json
import mimetypes
import os
import secrets
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

from config import HASH_LOAD_FACTOR_MAX, PACKAGE_ROOT, REPORT_DIR, TABLES_DIR

#: Directory holding the served static page and its assets.
WEB_DIR: str = os.path.join(str(PACKAGE_ROOT), "web")

#: Directories that may be served read-only as ``/static``.
STATIC_ROOTS: Dict[str, str] = {
    "figures": os.path.join(str(REPORT_DIR), "figures"),
    "tables": os.path.join(str(REPORT_DIR), "tables"),
    "diagrams": os.path.join(str(REPORT_DIR), "diagrams"),
}

#: Allowed static file extensions.
STATIC_EXTENSIONS = {".png", ".svg", ".csv", ".md", ".json", ".css", ".js"}

#: A single engine instance shared by all requests; the agent is read-only at
#: query time so concurrent requests are safe without a lock.
_ENGINE: Optional[object] = None
_ENGINE_LOCK = threading.Lock()
_BUILD_STATE: Dict[str, object] = {"running": False, "started": 0.0, "finished": 0.0, "error": ""}


def get_engine() -> object:
    """Return the process-wide engine, loading it on first use.

    Returns:
        The :class:`engine.Engine`.

    Complexity:
        Time O(1) after the first call (which unpickles the cache);
        space O(engine).
    """
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                from engine import get_engine as load

                _ENGINE = load(verbose=False)
    return _ENGINE


def _quartiles(values: List[float]) -> Dict[str, float]:
    """Five-number summary plus mean, for latency panels.

    Args:
        values: Measurements (milliseconds).

    Returns:
        Mapping with ``min``, ``p50``, ``p90``, ``p99``, ``max``, ``mean``.

    Complexity:
        Time O(n log n); space O(n).
    """
    if not values:
        return {"min": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    ordered = sorted(values)
    count = len(ordered)

    def at(fraction: float) -> float:
        """Nearest-rank percentile."""
        index = min(count - 1, max(0, int(round(fraction * (count - 1)))))
        return ordered[index]

    return {
        "min": ordered[0],
        "p50": at(0.50),
        "p90": at(0.90),
        "p99": at(0.99),
        "max": ordered[-1],
        "mean": sum(ordered) / count,
    }


#: Environment variable that fixes the build token across restarts.
BUILD_TOKEN_ENV = "LEXGRAPH_BUILD_TOKEN"

#: Secret required by ``POST /api/build``; empty means the endpoint is disabled.
_BUILD_TOKEN: str = ""


def configure_build_token(token: Optional[str] = None) -> str:
    """Set the secret that guards ``POST /api/build``.

    Args:
        token: Explicit secret; defaults to ``$LEXGRAPH_BUILD_TOKEN`` and then to
            a fresh random value.

    Returns:
        The active token.

    Complexity: Time O(1); space O(1).
    """
    global _BUILD_TOKEN
    _BUILD_TOKEN = token or os.environ.get(BUILD_TOKEN_ENV) or secrets.token_urlsafe(24)
    return _BUILD_TOKEN


def _token_matches(presented: str) -> bool:
    """Constant-time comparison of a presented token with the configured one.

    Args:
        presented: Value of the ``X-Build-Token`` header.

    Returns:
        ``True`` only when a token is configured and equal.

    Complexity: Time O(len(token)); space O(1).
    """
    if not _BUILD_TOKEN:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), _BUILD_TOKEN.encode("utf-8"))


#: Largest accepted request body; queries are a few hundred bytes.
MAX_BODY_BYTES: int = 1 << 20

#: Host names that identify this machine; ``""`` covers a missing ``Host`` header.
LOOPBACK_HOSTS: Tuple[str, ...] = ("127.0.0.1", "localhost", "::1", "")


def _hostname(value: str) -> str:
    """Extract the lower-case host name from a ``Host`` or ``Origin`` value.

    Handles ``name``, ``name:port``, ``[v6]``, ``[v6]:port`` and a bare ``v6``
    literal, which a naive ``split(":")`` cuts to an empty string.

    Args:
        value: Header value, optionally with a scheme (``http://host:port``).

    Returns:
        The host name without brackets or port.

    Complexity: Time O(len(value)); space O(len(value)).
    """
    host = value.strip().lower()
    if "://" in host:
        host = host.split("://", 1)[1].split("/", 1)[0]
    if host.startswith("["):
        return host[1:].split("]", 1)[0]
    if host.count(":") > 1:
        return host
    return host.split(":", 1)[0]


def info_payload() -> Dict[str, object]:
    """Metadata for the workbench header and the Corpora panel.

    Returns:
        JSON-ready mapping.

    Complexity:
        Time O(T) for collection statistics; space O(1).
    """
    engine = get_engine()
    news_index = engine.news_index  # type: ignore[attr-defined]
    legal_index = engine.legal_index  # type: ignore[attr-defined]
    graph = engine.graph  # type: ignore[attr-defined]
    kmeans = engine.kmeans  # type: ignore[attr-defined]
    news_stats = news_index.collection_statistics()
    legal_stats = legal_index.collection_statistics()
    return {
        "demo": False,
        "news": {
            "documents": news_index.N,
            "categories": len(engine.news.categories),  # type: ignore[attr-defined]
            "source": engine.news.source,  # type: ignore[attr-defined]
            "vocabulary": int(news_stats["vocabulary"]),
            "tokens": int(news_stats["tokens"]),
            "avgdl": round(news_stats["avgdl"], 2),
            "postings": int(news_stats["postings"]),
            "load_factor": round(news_stats["load_factor"], 3),
            "collisions": int(news_stats["collisions"]),
        },
        "legal": {
            "cases": legal_index.N,
            "source": engine.legal.source,  # type: ignore[attr-defined]
            "edges": graph.edge_count(),
            "edge_classes": graph.edge_type_counts(),
            "vocabulary": int(legal_stats["vocabulary"]),
        },
        "kmeans": {
            "k": kmeans.k,
            "iterations": kmeans.n_iter,
            "converged": kmeans.converged,
            "inertia": round(kmeans.inertia, 2),
            "vocabulary": engine.vectorizer.dimension,  # type: ignore[attr-defined]
            "seed": kmeans.seed,
        },
        "build": {
            "running": bool(_BUILD_STATE["running"]),
            "error": _BUILD_STATE["error"],
        },
    }


def query_payload(body: Dict[str, object]) -> Dict[str, object]:
    """Run one query.

    Args:
        body: Request body with ``query``, ``mode``, ``k``,
            ``probe_clusters`` and an optional ``edge_type`` citation-class
            filter for relational queries.

    Returns:
        The agent result as JSON.

    Raises:
        ValueError: On a missing or empty query.

    Complexity:
        Time dominated by the chosen retrieval path; space O(corpus) transient.
    """
    query = str(body.get("query", "")).strip()
    if not query:
        raise ValueError("query must not be empty")
    mode = str(body.get("mode", "baseline"))
    if mode not in ("baseline", "ml"):
        raise ValueError("mode must be 'baseline' or 'ml'")
    try:
        k = int(body.get("k", 10))
    except (TypeError, ValueError):
        k = 10
    try:
        probe = int(body.get("probe_clusters", 2))
    except (TypeError, ValueError):
        probe = 2
    k = max(1, min(k, 100))
    probe = max(1, min(probe, 20))
    edge_type = body.get("edge_type")
    edge_filter = str(edge_type).strip() if edge_type else None
    if edge_filter in ("", "any", "None"):
        edge_filter = None

    started = time.perf_counter()
    engine = get_engine()
    result = engine.query(  # type: ignore[attr-defined]
        query,
        mode=mode,
        k=k,
        probe_clusters=probe,
        compare_baseline=True,
        edge_type=edge_filter,
    )
    payload = result.to_dict()
    payload["server_ms"] = (time.perf_counter() - started) * 1000.0
    return payload


def load_summary() -> Dict[str, object]:
    """Read the last benchmark run from ``report/tables/summary.json``.

    Returns:
        The parsed summary, or an empty mapping when no run has been recorded.

    Complexity:
        Time O(file size); space O(file size).
    """
    path = os.path.join(str(TABLES_DIR), "summary.json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}


#: Queries timed live by the Complexity panel.
LIVE_QUERIES: Tuple[str, ...] = (
    "hockey playoffs goalie",
    "graphics texture rendering",
    "space shuttle orbit nasa",
    "government tax policy",
    "religion faith church",
)


def live_probe(engine: object) -> Dict[str, float]:
    """Time the real engine right now, so the panel shows more than a stored run.

    Args:
        engine: The loaded engine.

    Returns:
        ``bm25_ms`` and ``bm25_postings`` (mean over :data:`LIVE_QUERIES`),
        ``probe_ms`` (the K-Means assignment step) and, when the citation graph
        resolves the seed, ``bfs_ms`` and ``bfs_reached``.  Missing keys mean
        that probe could not run.

    Complexity:
        Time O(queries x P log K) plus one BFS; space O(corpus) transient.
    """
    live: Dict[str, float] = {}
    try:
        times: List[float] = []
        postings: List[float] = []
        for query in LIVE_QUERIES:
            result = engine.query(  # type: ignore[attr-defined]
                query, k=10, compare_baseline=False
            )
            times.append(float(result.total_ms))
            postings.append(float(result.stats.get("postings_visited", 0.0)))
        live["bm25_ms"] = sum(times) / len(times)
        live["bm25_postings"] = sum(postings) / len(postings)
        pruned = engine.query(  # type: ignore[attr-defined]
            LIVE_QUERIES[0], mode="ml", k=10, probe_clusters=2, compare_baseline=False
        )
        if pruned.path == "ml":
            live["probe_ms"] = float(pruned.stats.get("probe_ms", 0.0))
        graph = engine.query("which cases cite 06_584", k=5)  # type: ignore[attr-defined]
        if not graph.error:
            live["bfs_ms"] = float(graph.stats.get("bfs_ms", 0.0))
            live["bfs_reached"] = float(graph.stats.get("bfs_reached", 0.0))
    except Exception:  # noqa: BLE001 - a failed probe must not hide the stored run
        pass
    return live


def measured_notes(summary: Dict[str, object], live: Dict[str, float]) -> Dict[str, str]:
    """One sentence of measured evidence per operation, from real runs only.

    Args:
        summary: Parsed ``summary.json`` (may be empty).
        live: Result of :func:`live_probe`.

    Returns:
        Operation name -> note; an operation with no measurement is absent.

    Complexity:
        Time O(1); space O(operations).
    """
    notes: Dict[str, str] = {}
    compare = summary.get("compare", {}) or {}
    table = compare.get("hash")
    if table:
        notes["HashTable.put"] = (
            f"{table['n']:,} inserts took {table['insert_ms']:.0f} ms; Python dict "
            f"{table['dict_build_ms']:.1f} ms "
            f"({table['insert_ms'] / table['dict_build_ms']:.0f}x slower)."
        )
        notes["HashTable.get"] = (
            f"{table['n']:,} lookups took {table['lookup_ms']:.0f} ms; Python dict "
            f"{table['dict_lookup_ms']:.1f} ms. Load factor {table['load_factor']:.2f}."
        )
    heap = compare.get("heap")
    if heap:
        notes["TopKHeap.push"] = (
            f"Top-{heap['k']} of {heap['n']:,} scores: {heap['custom_ms']:.1f} ms; heapq "
            f"{heap['heapq_ms']:.1f} ms; same result: {'yes' if heap['same_result'] else 'NO'}."
        )
    if "bm25_ms" in live:
        notes["BM25.search"] = (
            f"Live: {live['bm25_ms']:.2f} ms mean over {len(LIVE_QUERIES)} queries, "
            f"{live['bm25_postings']:,.0f} postings visited on average."
        )
    bfs = compare.get("bfs") or {}
    parts: List[str] = []
    if bfs:
        text = f"Benchmark: {bfs['custom_ms']:.1f} ms reaching {bfs['custom_reached']:,} nodes"
        if isinstance(bfs.get("networkx"), dict):
            text += f"; networkx {bfs['networkx']['ms']:.2f} ms"
        parts.append(text + ".")
    if "bfs_ms" in live:
        parts.append(f"Live: {live['bfs_ms']:.1f} ms reaching {live['bfs_reached']:,.0f} cases.")
    if parts:
        notes["BFS"] = " ".join(parts)
    kmeans = compare.get("kmeans")
    fit = (summary.get("kmeans", {}) or {})
    if kmeans and isinstance(kmeans.get("sklearn"), dict):
        notes["KMeans.fit"] = (
            f"{kmeans['sample']:,} documents: {kmeans['custom_ms'] / 1000:.1f} s; sklearn "
            f"{kmeans['sklearn']['ms'] / 1000:.1f} s. Full corpus ran "
            f"{fit.get('iterations', '?')} iterations."
        )
    if "probe_ms" in live:
        notes["KMeans.predict_top_n"] = (
            f"Live: {live['probe_ms']:.3f} ms to assign a query to 2 clusters."
        )
    probes = (summary.get("query_time", {}) or {}).get("probe", {})
    if probes and "1" in probes:
        first = probes["1"]
        notes["agent cluster pruning"] = (
            f"Probing 1 cluster: {first['speedup']:.2f}x faster, "
            f"{first['recall'] * 100:.0f}% recall@10, "
            f"{first['pool_fraction'] * 100:.0f}% of the corpus scored."
        )
    return notes


def complexity_payload() -> Dict[str, object]:
    """Measured complexity data for the Complexity panel.

    Returns:
        Mapping with the operation list plus the measured scaling series from
        ``report/tables/summary.json`` when a benchmark run has produced it.

    Complexity:
        Time O(file size); space O(file size).
    """
    summary = load_summary()
    engine = get_engine()
    operations = [
        {
            "name": "HashTable.put",
            "structure": "hash table",
            "time": "O(1) expected, O(n) worst",
            "space": "O(1) amortised",
            "why": "Polynomial hash of the key, then one chain walk; resize doubles "
            "capacity and costs O(n) amortised over n inserts.",
        },
        {
            "name": "HashTable.get",
            "structure": "hash table",
            "time": "O(1) expected",
            "space": "O(1)",
            "why": "Same bucket probe; the expected chain length equals the load "
            f"factor, which a resize caps at {HASH_LOAD_FACTOR_MAX}.",
        },
        {
            "name": "TopKHeap.push",
            "structure": "bounded min-heap",
            "time": "O(log k)",
            "space": "O(1)",
            "why": "A candidate only enters when it beats the root; sift-up costs "
            "one root-to-leaf path.",
        },
        {
            "name": "BM25.search",
            "structure": "inverted index + heap",
            "time": "O(P log k)",
            "space": "O(N + k)",
            "why": "P postings are visited once and accumulated into a dense score "
            "array, then the heap keeps the best k.",
        },
        {
            "name": "BFS",
            "structure": "graph + ring queue",
            "time": "O(V + E)",
            "space": "O(V)",
            "why": "Every node is enqueued once and every adjacency entry scanned "
            "once; the visited bitmap makes the check O(1).",
        },
        {
            "name": "KMeans.fit",
            "structure": "sparse vectors + dense centroids",
            "time": "O(n k d T)",
            "space": "O(k d + n)",
            "why": "n documents x k centroids x d dimensions per assignment, "
            "repeated T iterations. The sparse-dot identity cuts d to nnz per "
            "document.",
        },
        {
            "name": "KMeans.predict_top_n",
            "structure": "dense centroids",
            "time": "O(k nnz + k log k)",
            "space": "O(k)",
            "why": "One sparse-dense dot per centroid, then a sort of k distances.",
        },
        {
            "name": "agent cluster pruning",
            "structure": "cluster filter",
            "time": "O(k + P)",
            "space": "O(k)",
            "why": "The per-query mask is one byte per cluster, and membership is two "
            "array indices rather than a hash.",
        },
    ]
    news = engine.news_index  # type: ignore[attr-defined]
    live = live_probe(engine)
    notes = measured_notes(summary, live)
    for operation in operations:
        operation["measured"] = notes.get(str(operation["name"]), "")
    return {
        "operations": operations,
        "live": live,
        "corpus": {
            "documents": news.N,
            "vocabulary": news.vocabulary_size(),
            "avgdl": round(news.average_document_length, 2),
            "total_tokens": news.total_length,
        },
        "measured": {
            "scalability": summary.get("scalability", {}),
            "graph": summary.get("graph", {}),
            "baseline_vs_ml": summary.get("query_time", {}),
            "kmeans": summary.get("kmeans", {}),
            "compare": summary.get("compare", {}),
        },
    }


def tests_payload() -> Dict[str, object]:
    """Structured results of the most recent test run.

    The payload comes from ``report/tables/tests.json``, written by
    ``web/run_tests.py``.  When it is missing the panel explains how to
    produce it rather than inventing results.

    Returns:
        Mapping with ``available``, ``passed``, ``failed``, ``duration`` and
        the per-test list.

    Complexity:
        Time O(file size); space O(file size).
    """
    path = os.path.join(str(TABLES_DIR), "tests.json")
    if not os.path.exists(path):
        return {
            "available": False,
            "hint": "Run `python -m web.run_tests` to generate report/tables/tests.json.",
            "tests": [],
        }
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        return {"available": False, "hint": f"could not read tests.json: {error}", "tests": []}
    payload["available"] = True
    return payload


def figures_payload() -> Dict[str, object]:
    """Inventory of report figures and tables, for the Results panel.

    Returns:
        Mapping with ``figures`` and ``tables`` lists of ``{name, url, bytes}``.

    Complexity:
        Time O(files); space O(files).
    """
    def scan(folder: str, prefix: str, extensions: Tuple[str, ...]) -> List[Dict[str, object]]:
        """List matching files in ``folder`` with their static URL."""
        directory = STATIC_ROOTS[folder]
        if not os.path.isdir(directory):
            return []
        found: List[Dict[str, object]] = []
        for name in sorted(os.listdir(directory)):
            if not name.lower().endswith(extensions):
                continue
            full = os.path.join(directory, name)
            found.append(
                {
                    "name": name,
                    "url": f"/static/{prefix}/{urllib.parse.quote(name)}",
                    "bytes": os.path.getsize(full),
                }
            )
        return found

    return {
        "figures": scan("figures", "figures", (".png", ".svg")),
        "tables": scan("tables", "tables", (".md", ".csv")),
        "diagrams": scan("diagrams", "diagrams", (".svg", ".png", ".md")),
        "summary": load_summary(),
    }


def rebuild_payload() -> Dict[str, object]:
    """Kick off an engine rebuild in a background thread.

    Returns:
        ``{"started": True}`` or a message when one is already running.

    Complexity:
        Time O(1) to start; the rebuild itself runs on a worker thread.
    """
    with _ENGINE_LOCK:
        if _BUILD_STATE["running"]:
            return {"started": False, "reason": "a build is already running"}
        _BUILD_STATE["running"] = True
        _BUILD_STATE["started"] = time.time()
        _BUILD_STATE["error"] = ""

    def worker() -> None:
        """Rebuild the engine and swap it in."""
        global _ENGINE
        try:
            from engine import build_engine, save_engine

            rebuilt = build_engine(verbose=False, progress=False)
            save_engine(rebuilt)
            _ENGINE = rebuilt
        except Exception as error:  # noqa: BLE001 - surface any failure to the UI
            _BUILD_STATE["error"] = f"{type(error).__name__}: {error}"
        finally:
            _BUILD_STATE["running"] = False
            _BUILD_STATE["finished"] = time.time()

    threading.Thread(target=worker, daemon=True).start()
    return {"started": True}


class WorkbenchHandler(BaseHTTPRequestHandler):
    """Request router for the workbench."""

    server_version = "LexgraphRAG/1.0"

    #: Seconds a connection may stall mid-request before its thread is released.
    timeout = 30

    # -- helpers -----------------------------------------------------------

    def _host_is_local(self) -> bool:
        """Reject non-loopback ``Host`` headers (DNS-rebinding defence).

        Returns:
            ``True`` when the request may be served.

        Complexity:
            Time O(len(host)); space O(1).
        """
        return _hostname(self.headers.get("Host") or "") in LOOPBACK_HOSTS

    def _content_length(self) -> Optional[int]:
        """Validate the ``Content-Length`` header of a POST.

        A negative value used to reach ``rfile.read`` and block the handler
        thread waiting for a body that never arrives.

        Returns:
            The body length, or ``None`` after a 400/413 response was sent.

        Complexity:
            Time O(1); space O(1).
        """
        header = self.headers.get("Content-Length")
        if header is None or not header.strip():
            return 0
        try:
            length = int(header.strip())
        except ValueError:
            length = -1
        if length < 0:
            self._send_json({"error": "Content-Length must be a non-negative integer"}, 400)
            return None
        if length > MAX_BODY_BYTES:
            self._send_json({"error": f"request body over {MAX_BODY_BYTES} bytes"}, 413)
            return None
        return length

    def _send_json(self, payload: object, status: int = 200) -> None:
        """Write a JSON response.

        Args:
            payload: JSON-serialisable object.
            status: HTTP status code.

        Complexity:
            Time O(response size); space O(response size).
        """
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: str, content_type: Optional[str] = None) -> None:
        """Stream a file to the client.

        Args:
            path: Absolute file path under an allowed root.
            content_type: Override for the detected MIME type.

        Complexity:
            Time O(file size); space O(chunk size).
        """
        try:
            with open(path, "rb") as handle:
                body = handle.read()
        except OSError:
            self._send_json({"error": "file not found"}, 404)
            return
        mime = content_type or mimetypes.guess_type(path)[0] or "application/octet-stream"
        textual = mime.startswith("text/") or mime in (
            "application/json",
            "image/svg+xml",
        )
        if textual and "charset" not in mime:
            mime += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _static_path(self, url_path: str) -> Optional[str]:
        """Resolve a ``/static/...`` URL to a safe absolute path.

        Args:
            url_path: Request path beginning with ``/static/``.

        Returns:
            An absolute path inside an allowed root, or ``None``.

        Complexity:
            Time O(len(path)); space O(1).
        """
        relative = urllib.parse.unquote(url_path[len("/static/") :])
        parts = [part for part in relative.replace("\\", "/").split("/") if part]
        if len(parts) < 2 or parts[0] not in STATIC_ROOTS:
            return None
        folder = STATIC_ROOTS[parts[0]]
        name = parts[-1]
        if name != os.path.basename(name) or ".." in parts:
            return None
        if os.path.splitext(name)[1].lower() not in STATIC_EXTENSIONS:
            return None
        candidate = os.path.join(folder, name)
        return candidate if os.path.isfile(candidate) else None

    def log_message(self, format_string: str, *args: object) -> None:
        """Quieter access log: method, path and status only.

        Args:
            format_string: Unused ``http.server`` format string.
            *args: Unused format arguments.

        Complexity: O(1).
        """
        return

    # -- verbs -------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        """Serve the page, the JSON API and static report assets.

        Complexity:
            Time dominated by the requested endpoint; space O(response size).
        """
        if not self._host_is_local():
            self._send_json({"error": "non-loopback Host header rejected"}, 403)
            return
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path

        if route in ("/", "/index.html", "/workbench.html"):
            page = os.path.join(WEB_DIR, "workbench.html")
            self._send_file(page, "text/html; charset=utf-8")
            return
        if route.startswith("/static/"):
            resolved = self._static_path(route)
            if resolved is None:
                self._send_json({"error": "not found"}, 404)
            else:
                self._send_file(resolved)
            return
        try:
            if route == "/api/info":
                self._send_json(info_payload())
            elif route == "/api/complexity":
                self._send_json(complexity_payload())
            elif route == "/api/tests":
                self._send_json(tests_payload())
            elif route == "/api/figures":
                self._send_json(figures_payload())
            elif route == "/api/health":
                self._send_json({"ok": True, "time": time.time()})
            else:
                self._send_json({"error": f"unknown route {route}"}, 404)
        except Exception as error:  # noqa: BLE001 - never drop the connection
            self._send_json({"error": f"{type(error).__name__}: {error}"}, 500)

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        """Handle ``/api/query`` and ``/api/build``.

        Complexity:
            Time dominated by the requested operation; space O(request body).
        """
        if not self._host_is_local():
            self._send_json({"error": "non-loopback Host header rejected"}, 403)
            return
        route = urllib.parse.urlparse(self.path).path
        origin = self.headers.get("Origin")
        if origin is not None and _hostname(origin) not in LOOPBACK_HOSTS:
            self._send_json({"error": "cross-origin request rejected"}, 403)
            return
        if route == "/api/build" and not _token_matches(self.headers.get("X-Build-Token") or ""):
            self._send_json({"error": "missing or invalid X-Build-Token"}, 403)
            return
        length = self._content_length()
        if length is None:
            return
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json({"error": "request body must be JSON"}, 400)
            return
        if not isinstance(body, dict):
            self._send_json({"error": "request body must be a JSON object"}, 400)
            return

        try:
            if route == "/api/query":
                self._send_json(query_payload(body))
            elif route == "/api/build":
                self._send_json(rebuild_payload())
            else:
                self._send_json({"error": f"unknown route {route}"}, 404)
        except ValueError as error:
            self._send_json({"error": str(error)}, 400)
        except Exception as error:  # noqa: BLE001 - never drop the connection
            self._send_json({"error": f"{type(error).__name__}: {error}"}, 500)


def serve(host: str = "127.0.0.1", port: int = 8000, rebuild: bool = False) -> None:
    """Start the workbench server.

    Args:
        host: Bind address.  Defaults to loopback; the handler rejects
            non-loopback ``Host`` headers regardless.
        port: Bind port.
        rebuild: Rebuild the engine before serving.

    Complexity:
        Time O(engine build) when ``rebuild`` is set, then O(1) to bind.
    """
    if rebuild:
        from engine import build_engine, save_engine

        print("[serve] rebuilding engine...")
        save_engine(build_engine(verbose=True, progress=True))

    token = configure_build_token()
    print("[serve] loading engine...")
    get_engine()
    server = ThreadingHTTPServer((host, port), WorkbenchHandler)
    print(f"[serve] LEXGRAPH-RAG workbench -> http://{host}:{port}/")
    print("[serve] endpoints: /api/info /api/query /api/tests /api/complexity /api/figures")
    print(f"[serve] POST /api/build needs header X-Build-Token: {token}")
    print("[serve] Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[serve] shutting down")
    finally:
        server.server_close()


__all__ = ["serve", "WorkbenchHandler", "info_payload", "query_payload"]
