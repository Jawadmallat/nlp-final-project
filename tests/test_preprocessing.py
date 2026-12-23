"""Tests for tokenization, phrase grouping and the dataset parsers."""
from pathlib import Path

from src.preprocessing import (filter_leakage, is_word, make_pair, parse_highlights, parse_ists,
                               sentence_key, tokenize)

WA = """<sentence id="7" status="">
// A cat , asleep
// The dog
<source>
1 A :
2 cat :
3 , :
4 asleep :
</source>
<translation>
1 The :
2 dog :
</translation>
<alignment>
1 2 <==> 1 2 // SIMI // 2 // A cat <==> The dog
4 <==> 0 // NOALI // NIL // asleep <==> -not aligned-
</alignment>
</sentence>
"""


def test_tokenize_separates_punctuation_and_keeps_compounds() -> None:
    """Punctuation is split off; hyphenated words and numbers stay whole."""
    words = tokenize("A  well-known man’s 3.5 dogs.")
    assert words == ["A", "well-known", "man's", "3.5", "dogs", "."]


def test_tokenize_empty_text() -> None:
    """Empty text has no words."""
    assert tokenize("   ") == []


def test_sentence_key_ignores_case_and_punctuation() -> None:
    """The leakage filter recognizes the same sentence in another spelling."""
    assert sentence_key("A man, running!") == sentence_key("a man running")


def test_each_word_is_in_exactly_one_phrase() -> None:
    """Phrases cover all words without overlap."""
    pair = make_pair("A man with a hard hat is dancing in the street.", "Nobody dances!")
    for side in "ab":
        positions = [i for phrase in pair[f"phrases_{side}"] for i in phrase]
        assert positions == [i for i, w in enumerate(pair[f"words_{side}"]) if is_word(w)]


def test_phrases_group_noun_chunks_with_their_preposition() -> None:
    """The phrases of an example sentence are as described."""
    pair = make_pair("A man is dancing in the street.", "x")
    groups = [" ".join(pair["words_a"][i] for i in phrase) for phrase in pair["phrases_a"]]
    assert groups == ["A man", "is dancing", "in the street"]


def test_parse_highlights() -> None:
    """Highlighted words of e-SNLI are mapped to word positions."""
    assert parse_highlights("A *man* is *sleeping.*") == (["A", "man", "is", "sleeping", "."],
                                                          [0, 1, 0, 1, 1])


def test_parse_ists(tmp_path: Path) -> None:
    """An iSTS alignment is read with its word positions and score."""
    path = tmp_path / "STSint.input.demo.wa"
    path.write_text(WA.replace(" :\n", " : \n"), encoding="utf-8")
    pair = parse_ists(path)[0]
    assert pair["words_a"] == ["A", "cat", ",", "asleep"]
    assert pair["gold_phrases_a"] == [[0, 1], [3]]
    assert pair["alignments"] == [{"a": [0, 1], "b": [0, 1], "type": "SIMI", "score": 2.0}]


def test_filter_leakage_removes_shared_sentences() -> None:
    """A pair that shares one sentence with the training data is dropped."""
    def pair(a: str, b: str) -> dict:
        """Build a minimal pair from two sentences."""
        return {"words_a": a.split(), "words_b": b.split()}

    data = {"stsb_train": [pair("one", "two")], "stsb_dev": [pair("three", "four")],
            "stsb_test": [pair("Two", "one"), pair("one", "nine")],
            "sick_test": [pair("three", "new"), pair("new", "newer")],
            "ists_train": [pair("p", "q"), pair("r", "s")], "ists_test": [pair("q", "z")]}
    filter_leakage(data)
    assert [p["overlap"] for p in data["stsb_test"]] == [True, False]
    assert data["sick_test"] == [pair("new", "newer")]
    assert data["ists_train"] == [pair("r", "s")]
