import pytest

from outlines.types.dsl import (
    QuantifyBetween,
    QuantifyExact,
    QuantifyMaximum,
    QuantifyMinimum,
    String,
)


@pytest.mark.parametrize("bad_count", [1.5, True, False, "2"])
def test_quantify_rejects_non_integer_and_bool_counts(bad_count):
    term = String("a")
    with pytest.raises(ValueError, match="non-negative integer"):
        QuantifyExact(term, bad_count)
    with pytest.raises(ValueError, match="non-negative integer"):
        QuantifyMinimum(term, bad_count)
    with pytest.raises(ValueError, match="non-negative integer"):
        QuantifyMaximum(term, bad_count)
    with pytest.raises(ValueError, match="non-negative integer"):
        QuantifyBetween(term, bad_count, 3)
    with pytest.raises(ValueError, match="non-negative integer"):
        QuantifyBetween(term, 1, bad_count)
