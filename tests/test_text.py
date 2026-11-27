import pytest

from groundrag.text import analyze, chunk_words, term_frequencies


def test_analyze_lowercases_stems_and_drops_stopwords():
    assert analyze("The Banks are LENDING to the borrowers") == ["bank", "lend", "borrow"]


def test_analyze_splits_on_punctuation_and_keeps_numbers():
    assert analyze("401(k) rollover, IRA-to-Roth") == ["401", "k", "rollov", "ira", "roth"]


def test_term_frequencies_counts_and_length():
    tf, dl = term_frequencies("tax tax refund")
    assert tf == {"tax": 2, "refund": 1} and dl == 3


def test_short_text_is_one_chunk():
    chunks = chunk_words("a b c", size=5, stride=3)
    assert [(c.ord, c.text) for c in chunks] == [(0, "a b c")]


def test_empty_text_has_no_chunks():
    assert chunk_words("   ") == []


def test_long_text_windows_overlap_and_cover_the_tail():
    words = [f"w{i}" for i in range(23)]
    chunks = chunk_words(" ".join(words), size=10, stride=8)
    starts = [int(c.text.split()[0][1:]) for c in chunks]
    assert starts == [0, 8, 13]                       # last window aligned to the end
    assert chunks[-1].text.split()[-1] == "w22"
    assert all(len(c.text.split()) == 10 for c in chunks)


def test_invalid_stride():
    with pytest.raises(ValueError):
        chunk_words("a b", size=5, stride=6)
