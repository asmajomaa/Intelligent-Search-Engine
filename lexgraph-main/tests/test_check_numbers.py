"""Tolerance rules of the report number checker."""

from __future__ import annotations

import pytest

from report.check_numbers import agrees


@pytest.mark.parametrize(
    "printed, want",
    [("3,077", 3077.0), ("19,202", 19202.0), ("268", 268.0)],
)
def test_exact_counts_accept_only_the_exact_value(printed, want):
    assert agrees(printed, want, "int")


@pytest.mark.parametrize(
    "printed, want",
    [("3,078", 3077.0), ("3,076", 3077.0), ("19,859", 19202.0), ("3077.0", 3077.0)],
)
def test_exact_counts_reject_any_difference_or_decimal_point(printed, want):
    assert not agrees(printed, want, "int")


def test_float_accepts_rounding_of_printed_digits():
    assert agrees("0.0949", 0.09494, "float")
    assert agrees("12.3", 12.34999, "float")


def test_float_rejects_a_different_value():
    assert not agrees("0.1040", 0.0949, "float")
    assert not agrees("12.4", 12.34, "float")
