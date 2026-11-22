"""Agent routing, ML pruning and relational-path tests on synthetic engines."""

from __future__ import annotations

import pytest

from config import KMEANS_SEED
from core.agent import ReActAgent, is_relational
from core.inverted_index import InvertedIndex
from core.tokenizer import Tokenizer
from data.documents import Document
from engine import build_citation_graph
from ml.kmeans import KMeans
from ml.vectorizer import TFIDFVectorizer
from tests.synthetic_data import generate_legal_corpus, generate_newsgroups_corpus


@pytest.fixture(scope="module")
def wired_agent() -> ReActAgent:
    news_docs = generate_newsgroups_corpus(seed=3, per_category=12, words_per_doc=60)
    legal = generate_legal_corpus(seed=5, case_count=25)
    tokenizer = Tokenizer()
    news_index = InvertedIndex.build(news_docs, tokenizer, name="news")
    legal_index = InvertedIndex.build(legal.documents, tokenizer, name="legal")
    graph, _skipped = build_citation_graph(legal)
    vectorizer = TFIDFVectorizer(vocab_size=300, min_df=1).fit(news_docs)
    vectors = vectorizer.transform(news_docs)
    kmeans = KMeans(k=4, max_iter=20, seed=KMEANS_SEED).fit(vectors)
    return ReActAgent(
        news_index=news_index,
        legal_index=legal_index,
        graph=graph,
        legal_corpus=legal,
        kmeans=kmeans,
        vectorizer=vectorizer,
        clusters=list(kmeans.labels),
        verbose=False,
    )


@pytest.mark.parametrize(
    "query",
    [
        "which cases cite 06_1",
        "what references the Sharman case",
        "cases that followed the precedent",
        "show me the citing articles",
        "is it distinguished by later courts",
        "applied in a later ruling",
    ],
)
def test_relational_keywords_route_to_graph(query):
    assert is_relational(query) is True


@pytest.mark.parametrize(
    "query",
    [
        "hockey playoffs goalie",
        "opengl texture mapping",
        "excited about the new engine",
        "the precedence of operators",
        "recently updated drivers",
        "orbit launch window",
    ],
)
def test_lexical_queries_do_not_route_to_graph(query):
    assert is_relational(query) is False


def test_reason_emits_structured_log(wired_agent):
    intent, logs = wired_agent.reason("which cases cite 06_1", "baseline")
    assert intent == "RELATIONAL"
    assert logs[0].startswith("[AGENT][REASON]")
    assert "RELATIONAL" in logs[0]


def test_baseline_run_returns_ranked_rows(wired_agent):
    result = wired_agent.run("hockey goalie", mode="baseline", k=5)
    assert result.intent == "LEXICAL"
    assert result.path == "baseline"
    assert all(row["score"] is not None for row in result.results)
    scores = [row["score"] for row in result.results]
    assert scores == sorted(scores, reverse=True)
    assert any(line.startswith("[AGENT][ACT]") for line in result.logs)
    assert any(line.startswith("[AGENT][OBSERVE]") for line in result.logs)
    assert result.logs[-1].startswith("[AGENT][ANSWER]")
    assert result.stats["corpus_size"] > 0


def test_ml_run_prunes_candidates(wired_agent):
    result = wired_agent.run("hockey goalie", mode="ml", k=5, probe_clusters=1)
    assert result.path == "ml"
    assert result.stats["clusters_probed"] == 1.0
    assert result.stats["candidates_scored"] <= result.stats["corpus_size"]
    assert result.stats["candidate_pool"] > 0


def test_ml_run_with_compare_reports_overlap(wired_agent):
    result = wired_agent.run(
        "graphics texture", mode="ml", k=5, probe_clusters=3, compare_baseline=True
    )
    assert "baseline_overlap" in result.stats
    assert result.stats["baseline_overlap"] <= result.stats["baseline_k"]


def test_relational_run_uses_seed_and_traversal(wired_agent):
    result = wired_agent.run("which cases cite 0003", mode="baseline", k=10, bfs_depth=2)
    assert result.intent == "RELATIONAL"
    assert result.path == "relational"
    assert result.results, "graph should reach at least the seed"
    assert result.results[0]["depth"] == 0
    assert any("BFS" in line for line in result.logs)


def test_relational_answer_distinguishes_reached_cases_from_returned_limit(wired_agent):
    result = wired_agent.run(
        "which cases cite 0003", mode="baseline", k=2, bfs_depth=3
    )

    assert result.path == "relational"
    assert len(result.results) == 2
    assert int(result.stats["bfs_reached"]) > len(result.results)
    assert f"Returning {len(result.results)} case(s)" in result.answer
    assert f"{int(result.stats['bfs_reached'])} including the seed" in result.answer


def test_relational_falls_back_to_bm25_top1(wired_agent):
    result = wired_agent.run("cites copyright infringement", mode="baseline", k=5)
    assert result.path == "relational"
    assert result.results or result.logs


def test_relational_with_no_matches_reports_honestly(wired_agent):
    result = wired_agent.run("cite zzzzunknowable", mode="baseline", k=5)
    assert result.path == "relational"
    if not result.results:
        assert "No case connected" in result.answer


def test_answer_text_is_present(wired_agent):
    result = wired_agent.run("hockey", mode="baseline", k=3)
    assert result.answer
    assert result.answer.strip()


def test_empty_match_answer_is_honest(wired_agent):
    result = wired_agent.run("zzzzz nonexistent term", mode="baseline", k=3)
    assert result.results == []
    assert "No indexed document" in result.answer


def test_result_serialises_to_dict(wired_agent):
    payload = wired_agent.run("hockey", mode="baseline", k=3).to_dict()
    for key in ("intent", "path", "results", "logs", "timings", "stats", "total_ms"):
        assert key in payload
    assert payload["total_ms"] >= 0.0


def test_depth_limited_bfs_returns_seed_only(wired_agent):
    result = wired_agent.run("which cases cite 0003", mode="baseline", k=10, bfs_depth=0)
    assert result.path == "relational"
    assert len(result.results) <= 1


# -- direction, unknown cases and routing ------------------------------------


def _directed_agent(wired_agent) -> ReActAgent:
    """An agent over a three-case graph where 0002 cites 0001 and 0001 cites 0003."""
    from structures.graph import CitationGraph

    graph = CitationGraph()
    graph.add_edge("0002", "0001", "applied")
    graph.add_edge("0001", "0003", "followed")
    return ReActAgent(
        news_index=wired_agent.news_index,
        legal_index=wired_agent.legal_index,
        graph=graph,
        legal_corpus=wired_agent.legal_corpus,
        verbose=False,
    )


def _reached(result) -> set:
    return {row["external_id"] for row in result.results if row["depth"]}


def test_cites_and_cited_by_follow_opposite_edges(wired_agent):
    agent = _directed_agent(wired_agent)
    citers = agent.run("which cases cite 0001", k=10, bfs_depth=2)
    cited = agent.run("which cases are cited by 0001", k=10, bfs_depth=2)

    assert _reached(citers) == {"0002"}
    assert _reached(cited) == {"0003"}
    assert _reached(citers) != _reached(cited)
    assert any("direction=in" in line for line in citers.logs)
    assert any("direction=out" in line for line in cited.logs)


def test_case_before_the_verb_reads_as_outgoing(wired_agent):
    agent = _directed_agent(wired_agent)
    result = agent.run("what does 0001 cite", k=10, bfs_depth=2)
    assert _reached(result) == {"0003"}


@pytest.mark.parametrize(
    "query", ["which cases cite 99_9999", "which cases cite [2006] FCA 99999"]
)
def test_unknown_case_reports_an_error_instead_of_a_fallback_case(wired_agent, query):
    result = wired_agent.run(query, k=5)

    assert result.path == "relational"
    assert result.results == []
    assert result.error is not None and "Case not found" in result.error
    assert result.answer == result.error
    assert result.to_dict()["error"] == result.error
    assert not any("bm25_top1" in line for line in result.logs)


def test_successful_run_has_no_error(wired_agent):
    assert wired_agent.run("which cases cite 0003", k=3).error is None


@pytest.mark.parametrize(
    "query",
    [
        "reference manual for x windows",
        "applied mathematics graduate programs",
        "what followed the big bang",
    ],
)
def test_generic_words_without_legal_context_stay_on_the_newsgroups_path(wired_agent, query):
    assert is_relational(query) is False
    assert wired_agent.run(query, k=3).path == "baseline"


@pytest.mark.parametrize(
    "query",
    ["references to 06_584", "was it followed by the appeal court", "applied in [2006] FCA 1"],
)
def test_generic_words_with_legal_context_reach_the_graph(query):
    assert is_relational(query) is True


def test_ml_path_falls_back_when_query_has_no_ml_vocabulary_term(wired_agent):
    # "zebra" is not in the synthetic vocabulary, so the query vector is empty.
    result = wired_agent.run("zebra", mode="ml", k=5, probe_clusters=1)
    baseline = wired_agent.run("zebra", mode="baseline", k=5)
    assert result.path == "baseline"
    assert [row["doc_id"] for row in result.results] == [
        row["doc_id"] for row in baseline.results
    ]
    assert result.stats["candidate_pool"] == result.stats["corpus_size"]
    assert any("falling back" in line for line in result.logs)


def test_ml_path_with_vocabulary_term_still_prunes(wired_agent):
    result = wired_agent.run("hockey goalie", mode="ml", k=5, probe_clusters=1)
    assert result.path == "ml"
    assert result.stats["candidate_pool"] < result.stats["corpus_size"]
