"""Seeded shuffle and stratified sampling used by the benchmarks."""

from __future__ import annotations

from data.documents import Document
from benchmarks.common import shuffled_corpus, stratified_sample


def test_shuffle_is_reproducible_renumbered_and_leaves_input_alone():
    items = [Document(i, f"x{i}", "t") for i in range(50)]
    first = shuffled_corpus(items, seed=7)
    again = shuffled_corpus(items, seed=7)
    assert [d.external_id for d in first] == [d.external_id for d in again]
    assert [d.external_id for d in first] != [d.external_id for d in items]
    assert [d.doc_id for d in first] == list(range(50))
    assert sorted(d.external_id for d in first) == sorted(d.external_id for d in items)
    assert [d.doc_id for d in items] == list(range(50))


def test_stratified_sample_covers_every_label():
    labels = [f"g{index % 20}" for index in range(500)] + ["g0"] * 300
    chosen = stratified_sample(labels, 100)
    assert len(chosen) == len(set(chosen)) == 100
    assert {labels[index] for index in chosen} == set(labels)


def test_stratified_sample_keeps_a_rare_label():
    labels = ["common"] * 95 + ["rare"] * 5
    chosen = stratified_sample(labels, 10)
    assert len(chosen) == 10
    assert "rare" in {labels[index] for index in chosen}
