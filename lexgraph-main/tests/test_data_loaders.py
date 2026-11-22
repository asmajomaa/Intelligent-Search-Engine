"""Dataset loader tests: research builds must never fall back to demo corpora."""

import pytest

import config
from data.load_legal_cases import load_legal_cases
from data.load_newsgroups import load_newsgroups


def test_newsgroups_loader_fails_when_real_dataset_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setenv("LEXGRAPH_NEWSGROUPS", str(tmp_path / "missing-news"))

    with pytest.raises(FileNotFoundError, match="20 Newsgroups dataset not found"):
        load_newsgroups()


def test_legal_loader_fails_when_real_dataset_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setenv("LEXGRAPH_LEGAL", str(tmp_path / "missing-legal"))

    with pytest.raises(FileNotFoundError, match="Legal Case Reports corpus not found"):
        load_legal_cases()


def test_newsgroups_generic_archive_has_accurate_source_label(tmp_path, monkeypatch):
    root = tmp_path / "20newsgroups"
    category = root / "comp.example"
    category.mkdir(parents=True)
    for number in range(3):
        (category / str(number)).write_text(
            f"Subject: sample\n\nA sufficiently long sample post body number {number}.\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setenv("LEXGRAPH_NEWSGROUPS", str(root))

    corpus = load_newsgroups()

    assert corpus.source == "20news-single-split"
    assert len(corpus.documents) == 3
    assert corpus.categories == ["comp.example"]


def _write_case(root, kind, case_id, body):
    folder = root / kind
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{case_id}.xml").write_text(body, encoding="utf-8")


def test_edges_without_a_class_are_labelled_unclassified(tmp_path):
    root = tmp_path / "corpus"
    for number in (1, 2, 3, 4):
        _write_case(
            root,
            "fulltext",
            f"06_{number}",
            f"<case><name>Case {number} v Crown [2006] FCA {number} (1 January 2006)</name>"
            f'<sentences><sentence id="s0">Judgment text number {number}.</sentence>'
            "</sentences></case>",
        )
    # 06_1 is cited by 06_2 according to citations_summ, which has no class.
    _write_case(
        root, "citations_summ", "06_1",
        '<citphrases><citphrase id="cp0.0" type=citing from="[2006] FCA 2">'
        "</citphrase></citphrases>",
    )
    # 06_3 cites 06_1 with a real class; 06_4 cites it with the class tag missing.
    _write_case(
        root, "citations_class", "06_3",
        "<citations><citation id=\"c0\"><class>applied</class>"
        "<tocase>Case 1 v Crown [2006] FCA 1 (1 January 2006)</tocase></citation></citations>",
    )
    _write_case(
        root, "citations_class", "06_4",
        "<citations><citation id=\"c0\">"
        "<tocase>Case 1 v Crown [2006] FCA 1 (1 January 2006)</tocase></citation></citations>",
    )

    corpus = load_legal_cases(root=str(root))

    assert sorted(corpus.edges) == [
        (1, 0, "unclassified"),
        (2, 0, "applied"),
        (3, 0, "unclassified"),
    ]
    assert "cited" not in {edge_class for _s, _t, edge_class in corpus.edges}


def _news_root(tmp_path, monkeypatch, layout):
    """``layout`` maps ``category -> [(file name, subject, body), ...]``."""
    root = tmp_path / "20newsgroups"
    for category, posts in layout.items():
        folder = root / category
        folder.mkdir(parents=True)
        for name, subject, body in posts:
            (folder / name).write_text(f"Subject: {subject}\n\n{body}\n", encoding="utf-8")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setenv("LEXGRAPH_NEWSGROUPS", str(root))


def test_cross_posted_duplicates_keep_the_first_and_warn_on_label_conflict(
    tmp_path, monkeypatch, caplog
):
    shared = "The same message was cross posted to two newsgroups."
    _news_root(tmp_path, monkeypatch, {
        "alt.a": [("1", "shared", shared),
                  ("2", "a two", "Another body that is unique to a2."),
                  ("3", "a three", "Yet another body that is unique to a3.")],
        "alt.b": [("1", "shared", shared),
                  ("2", "b two", "Another body that is unique to b2."),
                  ("3", "b three", "Yet another body that is unique to b3.")],
    })

    with caplog.at_level("WARNING", logger="data.load_newsgroups"):
        corpus = load_newsgroups()

    assert len(corpus.documents) == 5
    assert [d.external_id for d in corpus.documents if d.title == "shared"] == [
        "20newsgroups/alt.a/1"
    ]
    assert [d.doc_id for d in corpus.documents] == list(range(5))
    assert corpus.duplicates_removed == 1
    assert corpus.duplicate_label_conflicts == 1
    assert any("conflicting labels" in record.getMessage() for record in caplog.records)


def test_same_label_duplicates_are_dropped_without_a_warning(tmp_path, monkeypatch, caplog):
    body = "A post that was accidentally posted twice in one group."
    _news_root(tmp_path, monkeypatch, {
        "alt.a": [("1", "once", body),
                  ("2", "twice", body),
                  ("3", "other", "A different post that appears only once here.")],
    })

    with caplog.at_level("WARNING", logger="data.load_newsgroups"):
        corpus = load_newsgroups()

    assert [d.title for d in corpus.documents] == ["once", "other"]
    assert corpus.duplicates_removed == 1
    assert corpus.duplicate_label_conflicts == 0
    assert not caplog.records


def test_subject_is_indexed_but_not_shown_in_the_snippet(tmp_path, monkeypatch):
    _news_root(tmp_path, monkeypatch, {
        "alt.a": [(str(n), f"Quokka migration {n}", f"Plain body text number {n} goes here.")
                  for n in range(1, 4)],
    })

    first = load_newsgroups().documents[0]

    assert first.text.startswith("Quokka migration 1\n")
    assert "Plain body text number 1" in first.text
    assert first.title == "Quokka migration 1"
    assert "Quokka" not in first.snippet


def test_a_post_is_found_by_its_own_subject(tmp_path, monkeypatch):
    from core.bm25 import BM25
    from core.inverted_index import InvertedIndex
    from core.tokenizer import Tokenizer

    _news_root(tmp_path, monkeypatch, {
        "alt.a": [("1", "Quokka migration patterns", "Short text without the rare words."),
                  ("2", "Weather today", "It will rain on the quokka tomorrow."),
                  ("3", "Other", "Nothing relevant lives in this post at all.")],
    })
    documents = load_newsgroups().documents
    index = InvertedIndex.build(documents, Tokenizer())

    top = BM25(index).search("Quokka migration patterns", k=1)

    assert documents[top[0][1]].title == "Quokka migration patterns"
